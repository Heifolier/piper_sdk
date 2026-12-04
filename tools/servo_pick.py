#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""闭环视觉伺服抓取（IBVS，不需要深度）。

原理：
  * 目标像素 (u*,v*) = 夹爪中心在相机系的投影（由 T_EC 与工具偏移算得）
  * 每次循环：分割深色方块 → 取质心像素 (u,v) → 像素误差
  * 将像素误差换算成相机系平移（du ≈ fx·dx/z，z 由腕部高度估计）→ 转基座系 → 小步移动
  * 误差收敛后，按桌面高度下降到抓取高度 → 合爪 → 抬升

安全：每步都由 robot_control 安全层校验（步长、TCP、关节限位）；结束不调用 standby。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

sys.path.insert(0, "/home/wjh/handeye_calibration")

import numpy as np

from drivers.depth_camera import DepthCamera  # noqa: E402
from robot import PiperCommander, recover_joint_limits  # noqa: E402
from vision.geometry import load_handeye, robot_state_to_base  # noqa: E402


def rpy_zyx_to_matrix(rx, ry, rz):
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)],
                   [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0],
                   [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx


def dark_blob(bgr, gray_thr=95, min_area=500, max_area=60000, bottom_cut=0.85):
    """返回最像方块深色团块的质心像素与面积。"""
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mask = np.zeros((h, w), np.uint8)
    mask[gray < gray_thr] = 255
    mask[int(h * bottom_cut):, :] = 0        # 去掉底部夹爪手指
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        a = float(cv2.contourArea(c))
        if not (min_area <= a <= max_area):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        # 方块应接近矩形、不过于细长
        if bw < 12 or bh < 12:
            continue
        ar = max(bw, bh) / float(min(bw, bh))
        if ar > 3.0:
            continue
        rect = cv2.minAreaRect(c)
        rw, rh = rect[1]
        fill = a / float(max(rw * rh, 1.0))
        if fill < 0.5:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        u, v = M["m10"] / M["m00"], M["m01"] / M["m00"]
        score = a * fill
        if best is None or score > best[0]:
            best = (score, u, v, a, (x, y, bw, bh))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default="CC1Z862006E")
    ap.add_argument("--max-iter", type=int, default=12)
    ap.add_argument("--step-mm", type=float, default=18.0, help="每次修正最大平移（mm）")
    ap.add_argument("--tol-px", type=float, default=10.0)
    ap.add_argument("--table-z-mm", type=float, default=-12.0, help="桌面基座 z（标定板所在平面）")
    ap.add_argument("--grasp-height-mm", type=float, default=20.0, help="抓取点离桌面高度")
    ap.add_argument("--gripper-effort", type=int, default=400)
    ap.add_argument("--dry-run", action="store_true", help="只计算不运动")
    args = ap.parse_args()

    T_EC = load_handeye("/home/wjh/handeye_calibration/results/handeye.yaml")
    import yaml

    tool = yaml.safe_load(open("/home/wjh/handeye_calibration/configs/tool_offset.yaml"))
    t_E = np.asarray(tool["tool_offset_end_mm"], dtype=float) / 1000.0
    grasp_rpy = tuple(float(v) for v in tool.get("grasp_rpy_deg", (-149.3, -2.2, -93.3)))

    # 目标像素：夹爪中心在相机系的投影
    p_grip_C = np.linalg.inv(T_EC) @ np.concatenate([t_E, [1.0]])
    cam = DepthCamera(640, 480, 30, serial=args.serial)
    intr = cam.start()
    cam.stop()
    u_star = intr.fx * p_grip_C[0] / p_grip_C[2] + intr.cx
    v_star = intr.fy * p_grip_C[1] / p_grip_C[2] + intr.cy
    print("目标像素(夹爪中心投影): (%.0f, %.0f)" % (u_star, v_star), flush=True)

    cmd = PiperCommander(config="/home/wjh/handeye_calibration/configs/robot_control.yaml",
                         can="can1")
    report = {"ok": False, "target_px": [round(u_star, 1), round(v_star, 1)], "iters": []}
    try:
        cmd.connect()
        cmd.reset_abort()
        cmd.enable()
        try:
            recover_joint_limits(cmd, speed=5)
        except Exception:
            pass
        cmd.hold(seconds=0.3, speed=8)

        def frame():
            cam.start()
            f = None
            for _ in range(10):
                r = cam.read(timeout=1.5)
                if r is not None:
                    f = r
                    break
            cam.stop()
            return f

        converged = False
        for i in range(args.max_iter):
            st = cmd.read_state()
            T_BE = robot_state_to_base(st)
            f = frame()
            if f is None:
                report["iters"].append({"i": i, "error": "camera timeout"})
                break
            bgr = f[0]
            blob = dark_blob(bgr)
            if blob is None:
                report["iters"].append({"i": i, "error": "no block detected"})
                break
            _score, u, v, area, bbox = blob
            eu, ev = u - u_star, v - v_star
            # 相机系估计：像素误差 → 位移（z 用腕部到桌面距离估计）
            R_BC = T_BE[:3, :3] @ T_EC[:3, :3]
            z_est = max(0.15, float(st.z_mm) / 1000.0 - 0.02)
            dC = np.array([-eu * z_est / intr.fx, -ev * z_est / intr.fy, 0.0])
            dB = R_BC @ dC * 1000.0
            n = float(np.linalg.norm(dB[:2]))
            if n > args.step_mm:
                dB[:2] *= args.step_mm / n
            report["iters"].append({"i": i, "px": [round(u, 1), round(v, 1)],
                                    "err_px": [round(eu, 1), round(ev, 1)],
                                    "area": round(area, 0), "move_mm": np.round(dB, 1).tolist()})
            print("iter %d: block=(%.0f,%.0f) err=(%.0f,%.0f)px area=%.0f move=%s" % (
                i, u, v, eu, ev, area, np.round(dB, 1)), flush=True)
            if abs(eu) < args.tol_px and abs(ev) < args.tol_px:
                converged = True
                break
            if args.dry_run:
                continue
            cmd.reset_abort()
            cmd.move_pose_servo(st.x_mm + dB[0], st.y_mm + dB[1], st.z_mm,
                                st.rx_deg, st.ry_deg, st.rz_deg, speed_percent=8)
            time.sleep(0.35)
        report["converged"] = converged
        if args.dry_run:
            report["ok"] = True
            print(json.dumps(report, ensure_ascii=False)[:800])
            return 0
        if not converged:
            report["error"] = "servo did not converge"
            print(json.dumps(report, ensure_ascii=False)[:800])
            return 2

        # 下降：法兰 z = 桌面 + 抓取高度 + 工具偏移在基座系的 z 分量
        R_grasp = rpy_zyx_to_matrix(*grasp_rpy)
        flange_z = (args.table_z_mm + args.grasp_height_mm) / 1000.0 + (R_grasp @ t_E)[2]
        st = cmd.read_state()
        print("下降到法兰 z=%.1fmm（TCP z=%.1fmm）" % (
            flange_z * 1000, cmd.safety.tcp_z((st.x_mm, st.y_mm, flange_z * 1000,
                                               st.rx_deg, st.ry_deg, st.rz_deg))), flush=True)
        cmd.reset_abort()
        cmd.move_pose_servo(st.x_mm, st.y_mm, flange_z * 1000.0,
                            *grasp_rpy, speed_percent=6)
        time.sleep(0.4)
        # 合爪（超时说明夹到东西）
        grip_ok = True
        try:
            cmd.gripper(0.0, effort=args.gripper_effort)
        except Exception as exc:  # noqa: BLE001
            grip_ok = str(exc)[:80]
        st = cmd.read_state()
        report["gripper_mm"] = st.gripper_mm
        # 抬升
        cmd.reset_abort()
        cmd.move_pose_servo(st.x_mm, st.y_mm, st.z_mm + 120.0,
                            *grasp_rpy, speed_percent=8)
        st = cmd.read_state()
        report.update(ok=True, lifted_to=[round(st.x_mm, 1), round(st.y_mm, 1), round(st.z_mm, 1)],
                      gripper_after=[round(st.gripper_mm or -1, 1)], grip_note=grip_ok)
    finally:
        try:
            cam.stop()
        except Exception:
            pass
        try:
            cmd.close(standby=False)   # 保持使能
        except Exception:
            pass
    print(json.dumps(report, ensure_ascii=False)[:1200])
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
