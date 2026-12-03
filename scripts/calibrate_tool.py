#!/usr/bin/env python3
"""标定「法兰(TCP 反馈) → 夹爪夹持中心」的工具偏移（末端坐标系，mm），并落盘。

原理：
    末端位姿反馈对应 link6 法兰；夹爪夹持中心在其前下方固定偏移 t（末端系常数）。
    若人工把夹爪摆到"两指正好夹住物体"的位置，则
        P_grasp ≈ 物体几何中心（基座系，视觉测量）
        P_flange = 末端位姿（基座系）
        t_E = R_BE^T · (P_grasp - P_flange)
    再由 t_E 可对任意姿态反推：P_flange = P_grasp - R_BE · t_E

用法：
    # 人工摆好夹爪（两指夹住物体）后运行：
    python3 scripts/calibrate_tool.py --object-mode vision      # 用视觉测物体位置
    python3 scripts/calibrate_tool.py --object-xyz 400 -117 30  # 手动给夹持点(mm, 基座系)
产出：configs/tool_offset.yaml（含 t_E、标定时的 grasp_rpy、残差与时间戳）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_OUT = "configs/tool_offset.yaml"


def rpy_zyx_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default=None,
                    help="机械臂 CAN（默认取环境变量 PIPER_CAN，否则 can0；本机夹爪臂是 can1）")
    ap.add_argument("--camera-serial", default=None,
                    help="腕部相机序列号（默认取环境变量 ORBBEC_SERIAL）")
    ap.add_argument("--object-mode", choices=["vision", "manual"], default="vision")
    ap.add_argument("--object-xyz", nargs=3, type=float, default=None,
                    help="夹持点(基座系 mm)，--object-mode manual 时用")
    ap.add_argument("--grasp-height-ratio", type=float, default=0.45,
                    help="夹持高度 = 桌面 + ratio*物体高")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--save", default="debug/tool_calib")
    args = ap.parse_args()

    from drivers.piper_robot import PiperRobot

    can = args.can or os.environ.get("PIPER_CAN") or "can0"
    arm = PiperRobot(can=can, poll_hz=200)
    arm.start()
    try:
        time.sleep(0.4)
        st = arm.state()
        if st is None:
            print("[calib_tool] 读不到机械臂状态", file=sys.stderr)
            return 1
        flange = np.array([st.x_mm, st.y_mm, st.z_mm], dtype=float)
        rpy = (st.rx_deg, st.ry_deg, st.rz_deg)
        R = rpy_zyx_to_matrix(*rpy)
        print(f"[calib_tool] 法兰位姿 {np.round(flange,1)} mm, RPY {np.round(rpy,1)}")

        if args.object_mode == "manual":
            if args.object_xyz is None:
                print("[calib_tool] --object-mode manual 需要 --object-xyz", file=sys.stderr)
                return 2
            grasp = np.array(args.object_xyz, dtype=float)
            table_z = None
            obj_h = None
        else:
            # 用视觉测物体顶面中心 + 桌面高度
            from drivers.depth_camera import DepthCamera
            from vision.config import load_config
            from vision.geometry import load_handeye, robot_state_to_base
            from vision.pipeline import locate_scene

            cfg_v = load_config()
            T_EC = load_handeye("results/handeye.yaml")
            serial = args.camera_serial or os.environ.get("ORBBEC_SERIAL") or ""
            cam = DepthCamera(640, 480, 30, serial=serial or None)
            intr = cam.start()
            best = None
            try:
                for _ in range(10):
                    bgr, depth, _ = cam.read(timeout=2.0)
                    st2 = arm.state()
                    K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]])
                    dist = np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3])
                    d = locate_scene(bgr, depth, K, robot_state_to_base(st2), T_EC,
                                     cfg=cfg_v, dist=dist).to_dict()
                    if d["object"]["ok"]:
                        best = d
                        break
                    time.sleep(0.3)
            finally:
                cam.stop()
            if best is None:
                print("[calib_tool] 视觉未检测到目标物体；可用 --object-mode manual "
                      "--object-xyz 手动给夹持点", file=sys.stderr)
                return 3
            top = np.array(best["object"]["top_xyz_m"], dtype=float) * 1000.0
            size = best["object"].get("size_mm") or [80, 80, 50]
            table_z = float(best.get("table_z_m") or 0.0) * 1000.0
            obj_h = float(size[2]) if len(size) >= 3 else 50.0
            grasp = np.array([top[0], top[1], table_z + args.grasp_height_ratio * obj_h])
            print(f"[calib_tool] 视觉: top={np.round(top,1)} size={np.round(size,1)} "
                  f"table_z={table_z:.1f} -> 夹持点={np.round(grasp,1)}")

        delta = grasp - flange
        t_E = R.T @ delta
        print(f"[calib_tool] delta(base)={np.round(delta,2)} mm, |d|={np.linalg.norm(delta):.1f}")
        print(f"[calib_tool] **工具偏移 t_E = {np.round(t_E,2)} mm, |t|={np.linalg.norm(t_E):.1f}**")
        print(f"[calib_tool]   end 系分量: x={t_E[0]:.1f} y={t_E[1]:.1f} z={t_E[2]:.1f}"
              f"（z 应约等于夹爪长度 ~100mm）")
        if not (60.0 <= abs(t_E[2]) <= 160.0):
            print("[calib_tool] 警告：z 分量不在 60~160mm，标定可能不可靠（夹爪是否真的夹住物体？）")

        out = {
            "tool_offset_end_mm": [float(v) for v in t_E],
            "tool_offset_norm_mm": float(np.linalg.norm(t_E)),
            "grasp_rpy_deg": [float(v) for v in rpy],
            "calibrated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "object_mode": args.object_mode,
            "object_grasp_xyz_mm": [float(v) for v in grasp],
            "flange_pose_mm_deg": [float(st.x_mm), float(st.y_mm), float(st.z_mm),
                                   float(st.rx_deg), float(st.ry_deg), float(st.rz_deg)],
            "note": "P_flange = P_grasp - R_BE @ t_E；用于把视觉目标换算成末端目标",
        }
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            yaml.safe_dump(out, fh, allow_unicode=True, sort_keys=False)
        os.makedirs(args.save, exist_ok=True)
        with open(os.path.join(args.save, "tool_calib.json"), "w") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
        print(f"[calib_tool] 已写入 {args.out}")
        return 0
    finally:
        arm.stop()


if __name__ == "__main__":
    raise SystemExit(main())
