#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓取验证：用「手眼标定 + 工具偏移」把视觉目标换算成法兰位姿并执行抓取。

验证的是两件事：
1. results/handeye.yaml（相机→法兰）是否准
2. configs/tool_offset.yaml（法兰→夹爪中心）是否准

用法（先 dry-run 看数值，再真机执行）：
    # 1) 拍图，自己选物体顶面中心像素
    python3 tools/grasp_verify.py --snapshot
    # 2) 只算不动
    python3 tools/grasp_verify.py --pixel 320 260 --grasp-drop-mm 25 --dry-run
    # 3) 真机执行（小步慢速）
    python3 tools/grasp_verify.py --pixel 320 260 --grasp-drop-mm 25 --execute --i-understand

动作序列：先到物体上方 8cm → 下降到抓取高度 → 合夹爪 → 抬升 8cm。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 机器人主机实测的抓取姿态（工具朝下），可在本机微调
DEFAULT_GRASP_RPY = (-149.3, -2.2, -93.3)


def rpy_zyx_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def main() -> int:
    ap = argparse.ArgumentParser(description="手眼+工具偏移 抓取验证")
    ap.add_argument("--can", default=None)
    ap.add_argument("--camera-serial", default=None)
    ap.add_argument("--pixel", nargs=2, type=float, default=None, metavar=("U", "V"))
    ap.add_argument("--grasp-drop-mm", type=float, default=25.0,
                    help="从物体顶面往下降多少 mm 作为抓取高度（方块半高左右）")
    ap.add_argument("--approach-mm", type=float, default=80.0, help="上方接近高度")
    ap.add_argument("--lift-mm", type=float, default=80.0, help="抓后抬升高度")
    ap.add_argument("--grasp-rpy", nargs=3, type=float, default=list(DEFAULT_GRASP_RPY))
    ap.add_argument("--speed", type=int, default=12, help="运动速度百分比(1~30)")
    ap.add_argument("--board-fallback", action="store_true",
                    help="深度无效时用棋盘平面反算物体位置（只需彩色+手眼）")
    ap.add_argument("--board-grasp-mm", type=float, default=20.0,
                    help="棋盘兜底模式下，抓取点在棋盘平面上方多少 mm")
    ap.add_argument("--effort", type=int, default=400,
                    help="合夹爪力度(默认 400；纸盒等易损物体建议 200~400，硬物可 800)")
    ap.add_argument("--plane-z-mm", type=float, default=None,
                    help="手动指定桌面平面高度(mm,基座系)：深度无效时用该平面反算（推荐 0）")
    ap.add_argument("--snapshot", action="store_true", help="只拍一张图（用于选像素）")
    ap.add_argument("--save", default=str(ROOT / "debug" / "grasp_verify.jpg"))
    ap.add_argument("--dry-run", action="store_true", help="只计算不运动")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--i-understand", action="store_true")
    args = ap.parse_args()
    if args.execute and not args.i_understand:
        print("[grasp] --execute 需要同时加 --i-understand", file=sys.stderr)
        return 2
    if not args.dry_run and not args.execute and not args.snapshot:
        print("[grasp] 需要 --dry-run / --execute / --snapshot 之一", file=sys.stderr)
        return 2

    import cv2
    import yaml

    from drivers.depth_camera import DepthCamera
    from drivers.piper_robot import PiperRobot
    from vision.geometry import load_handeye, pixel_to_base, robot_state_to_base

    can = args.can or os.environ.get("PIPER_CAN") or "can1"
    serial = args.camera_serial or os.environ.get("ORBBEC_SERIAL") or "CC1Z862006E"

    # 工具偏移
    with open(ROOT / "configs" / "tool_offset.yaml", "r", encoding="utf-8") as fh:
        t_E = np.asarray(yaml.safe_load(fh)["tool_offset_end_mm"], dtype=float)

    arm = PiperRobot(can=can, poll_hz=200)
    arm.start()
    cam = DepthCamera(640, 480, 30, serial=serial)
    try:
        intr = cam.start()
        bgr, depth, _ = cam.read(timeout=3.0)
    finally:
        cam.stop()
    st = arm.state()
    if st is None:
        arm.stop()
        print("[grasp] 读不到机械臂状态", file=sys.stderr)
        return 1
    if args.snapshot:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.save, bgr)
        arm.stop()
        print(f"[grasp] 已拍图: {args.save}（用它选物体顶面中心像素，然后 --pixel u v）")
        return 0

    T_BE = robot_state_to_base(st)
    T_EC = load_handeye(ROOT / "results" / "handeye.yaml")
    K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]])
    dist = np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3], dtype=float)

    u, v = int(round(args.pixel[0])), int(round(args.pixel[1]))
    r = 4
    patch = depth[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].astype(np.float64)
    valid = patch[patch > 0]
    p_top = None
    d_mm = -1.0
    if valid.size > 0:
        d_mm = float(np.median(valid))
        p_top = pixel_to_base(u, v, d_mm, K, T_BE, T_EC, dist=dist) * 1000.0
        p_grasp = p_top.copy()
        p_grasp[2] -= args.grasp_drop_mm
    elif args.plane_z_mm is not None:
        # 已知平面 z=plane_z（基座系）+ 相机位姿（手眼）-> 像素射线求交
        T_BC = T_BE @ T_EC
        origin_B = T_BC[:3, 3]
        und = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, dist)
        d_C = np.array([und[0, 0, 0], und[0, 0, 1], 1.0], dtype=float)
        d_B = T_BC[:3, :3] @ d_C
        z0 = float(args.plane_z_mm) / 1000.0
        if d_B[2] >= -1e-9:
            arm.stop()
            print("[grasp] 像素射线朝上，无法与桌面平面相交", file=sys.stderr)
            return 3
        ttt = (z0 - origin_B[2]) / d_B[2]
        p_hit = origin_B + ttt * d_B
        p_grasp = p_hit * 1000.0
        p_grasp[2] = args.plane_z_mm + args.board_grasp_mm
        p_top = p_grasp.copy()
        print("[grasp] 深度无效 -> 用桌面平面 z=%.1fmm 反算（相机位姿+像素射线）" % args.plane_z_mm)
        d_mm = -1.0
    elif args.board_fallback:
        # 用棋盘平面反算：检测整板 -> 板平面(基座系) -> 像素射线与平面相交
        from calibration.chessboard import detect as detect_board, object_points
        ok, corners, meta = detect_board(bgr, (10, 7))
        if not ok or corners is None:
            arm.stop()
            print("[grasp] 深度无效且棋盘检测失败（需要完整棋盘在画面里）", file=sys.stderr)
            return 4
        objp = object_points(10, 7, 0.030).astype(np.float64)
        okp, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
        if not okp:
            arm.stop()
            print("[grasp] 棋盘 PnP 失败", file=sys.stderr)
            return 4
        R_CG, _ = cv2.Rodrigues(rvec)
        T_CG = np.eye(4)
        T_CG[:3, :3] = R_CG
        T_CG[:3, 3] = np.asarray(tvec, dtype=float).reshape(3)
        T_BG = T_BE @ (T_EC @ T_CG)      # 棋盘 -> 基座
        # 相机在基座系的位姿
        T_BC = T_BE @ T_EC
        origin_B = T_BC[:3, 3]
        # 像素射线（相机系）-> 基座系方向
        und = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, dist)
        d_C = np.array([und[0, 0, 0], und[0, 0, 1], 1.0], dtype=float)
        d_B = T_BC[:3, :3] @ d_C
        # 棋盘平面：法向 = T_BG 的 z 轴，过 T_BG 原点
        n_B = T_BG[:3, 2]
        p0_B = T_BG[:3, 3]
        denom = float(np.dot(n_B, d_B))
        if abs(denom) < 1e-9:
            arm.stop()
            print("[grasp] 射线与棋盘平面平行", file=sys.stderr)
            return 4
        tt = float(np.dot(n_B, p0_B - origin_B)) / denom
        p_hit = origin_B + tt * d_B
        p_top = p_hit * 1000.0            # 物体底面（棋盘平面）上的点
        p_grasp = p_top.copy()
        p_grasp[2] += args.board_grasp_mm
        print("[grasp] 深度无效 -> 用棋盘平面反算（棋盘角点 %d/70）" % int(meta.get("n", 0)))
        d_mm = -1.0
    else:
        arm.stop()
        print(f"[grasp] 像素 ({u},{v}) 没有有效深度（可加 --board-fallback 用棋盘平面兜底）",
              file=sys.stderr)
        return 3

    R_GE = rpy_zyx_to_matrix(*args.grasp_rpy)          # 末端目标姿态（基座系）
    p_flange = p_grasp - R_GE @ t_E                   # 法兰目标位置
    p_approach = p_flange.copy()
    p_approach[2] += args.approach_mm

    print("[grasp] 当前法兰: [%.1f, %.1f, %.1f] mm" % (st.x_mm, st.y_mm, st.z_mm))
    print("[grasp] 物体顶面(基座): [%.1f, %.1f, %.1f] mm (depth %.1fmm, 像素 %d,%d)" % (
        p_top[0], p_top[1], p_top[2], d_mm, u, v))
    print("[grasp] 抓取点(基座):   [%.1f, %.1f, %.1f] mm" % tuple(p_grasp))
    print("[grasp] 工具偏移 t_E:   [%.1f, %.1f, %.1f] mm" % tuple(t_E))
    print("[grasp] 法兰目标:       [%.1f, %.1f, %.1f] mm (RPY %.1f/%.1f/%.1f)" % (
        p_flange[0], p_flange[1], p_flange[2], *args.grasp_rpy))
    print("[grasp] 接近点(上方):   [%.1f, %.1f, %.1f] mm" % tuple(p_approach))
    print("[grasp] 运动距离: 接近 %.1f mm, 下降 %.1f mm" % (
        np.linalg.norm(p_approach - np.array([st.x_mm, st.y_mm, st.z_mm])), args.approach_mm))
    if p_grasp[2] < 5.0:
        print("[grasp] 警告：抓取点 Z < 5mm，可能撞桌面，请检查 --grasp-drop-mm", file=sys.stderr)

    if args.dry_run:
        arm.stop()
        print("[grasp] dry-run 结束（未运动）")
        return 0

    # ---- 真机执行 ----
    from robot import PiperCommander

    arm.stop()
    cmd = PiperCommander(config=str(ROOT / "configs" / "robot_control.yaml"), can=can)
    pose_approach = [p_approach[0], p_approach[1], p_approach[2], *args.grasp_rpy]
    pose_grasp = [p_flange[0], p_flange[1], p_flange[2], *args.grasp_rpy]
    pose_lift = [p_flange[0], p_flange[1], p_flange[2] + args.lift_mm, *args.grasp_rpy]
    try:
        cmd.connect()
        cmd.reset_abort()
        cmd.enable()
        # 示教拖动后关节可能略超软限位（0x04），先夹回限位内再保持
        try:
            from robot import recover_joint_limits
            recover_joint_limits(cmd, speed=5)
        except Exception as exc:  # noqa: BLE001
            print("[grasp] 限位恢复警告: " + str(exc)[:100])
        cmd.hold(seconds=0.4, speed=args.speed)
        print("[grasp] 打开夹爪 → 移动到接近点 ...")
        cmd.gripper(100.0, effort=800)
        cmd.move_pose_servo(*pose_approach, speed_percent=args.speed)
        print("[grasp] 下降到抓取点 ...")
        cmd.move_pose_servo(*pose_grasp, speed_percent=max(5, args.speed - 4))
        print("[grasp] 合夹爪 ...（夹到物体时到不了 0mm，超时属正常）")
        try:
            cmd.gripper(0.0, effort=args.effort)
        except Exception as exc:  # noqa: BLE001
            print("[grasp] 夹爪未到目标位置（可能已夹住物体）: " + str(exc)[:80])
        import time as _t
        _t.sleep(0.8)
        print("[grasp] 抬升 ...")
        cmd.move_pose_servo(*pose_lift, speed_percent=args.speed)
        print("[grasp] 完成：抬升后请检查物体是否被夹住（夹爪开度）")
        st2 = cmd.read_state()
        if st2 is not None:
            print("[grasp] 夹爪开度: %.1f mm（>10mm 可能夹到物体；≈0 说明空抓）" % (st2.gripper_mm or -1))
        # 不再调用 standby：保持电机使能，避免高位掉臂
    finally:
        try:
            cmd.close(standby=False)
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
