#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测量：给腕部相机画面里的一个像素 + 深度，算出该点在**机械臂基座系**的 3D 坐标。

用于工具偏移标定（--object-mode manual）：先量出"夹持点"在基座系的坐标，再让夹爪夹住物体。

用法：
    # 1) 只拍一张图（自己找像素）
    python3 tools/measure_point.py --can can1 --save debug/measure.jpg
    # 2) 给出像素（u v），输出基座系坐标
    python3 tools/measure_point.py --can can1 --pixel 320 240
    # 3) 想让抓取点抬高一点（桌面上的方块，抓中间高度）
    python3 tools/measure_point.py --can can1 --pixel 320 240 --z-offset-mm 20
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


def main() -> int:
    ap = argparse.ArgumentParser(description="像素+深度 → 基座系三维点")
    ap.add_argument("--can", default=None, help="机械臂 CAN（默认 env PIPER_CAN 或 can1）")
    ap.add_argument("--camera-serial", default=None, help="腕部相机序列号")
    ap.add_argument("--pixel", nargs=2, type=float, default=None, metavar=("U", "V"))
    ap.add_argument("--z-offset-mm", type=float, default=0.0,
                    help="在基座系 Z 上再加的偏移（例如抓方块中间高度）")
    ap.add_argument("--handeye", default=str(ROOT / "results" / "handeye.yaml"))
    ap.add_argument("--save", default=str(ROOT / "debug" / "measure.jpg"))
    ap.add_argument("--radius", type=int, default=3, help="取深度时在像素周围取中值半径")
    args = ap.parse_args()

    import cv2

    from drivers.depth_camera import DepthCamera
    from drivers.piper_robot import PiperRobot
    from vision.geometry import load_handeye, pixel_to_base, robot_state_to_base

    can = args.can or os.environ.get("PIPER_CAN") or "can1"
    serial = args.camera_serial or os.environ.get("ORBBEC_SERIAL") or "CC1Z862006E"

    arm = PiperRobot(can=can, poll_hz=200)
    arm.start()
    cam = DepthCamera(640, 480, 30, serial=serial)
    try:
        intr = cam.start()
        bgr, depth, _ = cam.read(timeout=3.0)
    finally:
        cam.stop()
        st = arm.state()
        arm.stop()

    if st is None:
        print("[measure] 读不到机械臂状态", file=sys.stderr)
        return 1
    T_BE = robot_state_to_base(st)
    T_EC = load_handeye(args.handeye)
    K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]])
    dist = np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3], dtype=float)

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.save, bgr)
    print(f"[measure] 图像: {args.save}  (640x480)")
    print(f"[measure] 法兰位姿: [{st.x_mm:.1f}, {st.y_mm:.1f}, {st.z_mm:.1f}] mm "
          f"RPY [{st.rx_deg:.1f}, {st.ry_deg:.1f}, {st.rz_deg:.1f}]")

    if args.pixel is None:
        print("[measure] 未给 --pixel：请从图像里选一个像素再运行（例如 --pixel 320 240）")
        return 0

    u, v = int(round(args.pixel[0])), int(round(args.pixel[1]))
    r = max(1, int(args.radius))
    patch = depth[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].astype(np.float64)
    valid = patch[patch > 0]
    if valid.size == 0:
        print(f"[measure] 像素 ({u},{v}) 周围没有有效深度（0）", file=sys.stderr)
        return 2
    d_mm = float(np.median(valid))
    p_base = pixel_to_base(u, v, d_mm, K, T_BE, T_EC, dist=dist) * 1000.0
    p_base[2] += float(args.z_offset_mm)
    print(f"[measure] 像素 ({u},{v}) 深度中值 {d_mm:.1f} mm")
    print(f"[measure] 基座系坐标: X={p_base[0]:.1f}  Y={p_base[1]:.1f}  Z={p_base[2]:.1f} mm")

    vis = bgr.copy()
    cv2.drawMarker(vis, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(vis, f"({u},{v}) d={d_mm:.0f}mm", (max(0, u - 80), max(20, v - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(args.save, vis)
    print(f"[measure] 标注图: {args.save}")
    print("RESULT_XYZ_MM " + " ".join(f"{v:.2f}" for v in p_base))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
