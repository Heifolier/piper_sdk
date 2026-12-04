#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用腕部 RGB-D 量桌面上物体的尺寸与位置（以标定板平面为基准）。

输出：物体在板系的包围盒尺寸（长宽高 mm）、中心位置（基座系 mm），并保存标注图。
用法：python3 tools/measure_box.py [--min-height-mm 8]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description="量物体尺寸（板平面为基准）")
    ap.add_argument("--can", default=None)
    ap.add_argument("--serial", default=None)
    ap.add_argument("--min-height-mm", type=float, default=8.0,
                    help="高于板面多少 mm 才算物体")
    ap.add_argument("--max-height-mm", type=float, default=150.0)
    ap.add_argument("--step", type=int, default=2, help="深度采样步长（像素）")
    ap.add_argument("--max-dist-m", type=float, default=0.6, help="只看相机前方多远内的点")
    ap.add_argument("--cluster-radius-mm", type=float, default=120.0)
    ap.add_argument("--save", default=str(ROOT / "debug" / "measure_box.jpg"))
    args = ap.parse_args()

    import cv2
    import yaml

    from drivers.depth_camera import DepthCamera
    from drivers.piper_robot import PiperRobot
    from vision.geometry import load_handeye, robot_state_to_base

    can = args.can or os.environ.get("PIPER_CAN") or "can1"
    serial = args.serial or os.environ.get("ORBBEC_SERIAL") or "CC1Z862006E"

    ext = yaml.safe_load(open(ROOT / "results" / "extrinsic_third.yaml"))
    T_BG = np.asarray(ext["T_B_G"], dtype=float)   # 板 -> 基座
    T_EC = load_handeye(ROOT / "results" / "handeye.yaml")

    arm = PiperRobot(can=can, poll_hz=200)
    arm.start()
    cam = DepthCamera(640, 480, 30, serial=serial)
    intr = cam.start()
    try:
        bgr, depth, _ = cam.read(timeout=3.0)
        st = arm.state()
    finally:
        cam.stop()
        arm.stop()

    K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]])
    dist = np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3], dtype=float)
    T_BE = robot_state_to_base(st)
    T_BC = T_BE @ T_EC
    print("法兰:", round(st.x_mm, 1), round(st.y_mm, 1), round(st.z_mm, 1))

    # 深度像素 -> 相机系 -> 基座系 -> 板系
    h, w = depth.shape
    ys, xs = np.mgrid[0:h:args.step, 0:w:args.step]
    zs = depth[ys, xs].astype(np.float64) / 1000.0
    valid = zs > 0
    if valid.sum() < 50:
        print("[measure] 有效深度太少:", int(valid.sum()))
        return 1
    xsn = (xs[valid] - intr.cx) / intr.fx
    ysn = (ys[valid] - intr.cy) / intr.fy
    pts_C = np.stack([xsn * zs[valid], ysn * zs[valid], zs[valid]], axis=1)
    pts_B = (T_BC[:3, :3] @ pts_C.T).T + T_BC[:3, 3]
    T_GB = np.linalg.inv(T_BG)
    pts_G = (T_GB[:3, :3] @ pts_B.T).T + T_GB[:3, 3]

    # 只看近处（相机系距离）+ 板面上方合理高度
    near = np.linalg.norm(pts_C, axis=1) < args.max_dist_m
    # 限定在标定板附近（板系坐标窗口），排除桌面/背景
    in_window = ((np.abs(pts_G[:, 0] - 0.135) < 0.22) & (np.abs(pts_G[:, 1] - 0.090) < 0.18))
    # 板系的 z 轴朝下（实测 T_BG 法向 ≈ -z），所以"板面上方"= z 更负
    height = -pts_G[:, 2]
    mask = near & in_window & (height > args.min_height_mm / 1000.0) & (height < args.max_height_mm / 1000.0)
    cand = pts_G[mask]
    # 取最大簇：以中位点为中心，迭代收缩
    obj = cand
    for _ in range(3):
        if len(obj) < 100:
            break
        c = np.median(obj, axis=0)
        d = np.linalg.norm(obj - c, axis=1)
        keep = d < args.cluster_radius_mm / 1000.0
        if keep.sum() < 100:
            break
        obj = obj[keep]
    print("[measure] 深度有效比 %.1f%%，平面以上点 %d 个" % (
        100.0 * valid.mean(), len(obj)))
    if len(obj) < 100:
        print("[measure] 平面上方点太少，物体可能不在视野里")
        cv2.imwrite(args.save, bgr)
        return 2

    mn, mx = obj.min(axis=0), obj.max(axis=0)
    dims = (mx - mn) * 1000.0
    center_G = (mn + mx) / 2.0
    center_B = T_BG[:3, :3] @ center_G + T_BG[:3, 3]
    print("[measure] 物体在板系的包围盒: 长 %.1f × 宽 %.1f × 高 %.1f mm" % tuple(dims))
    print("[measure] 物体中心(板系): %s mm" % np.round(center_G * 1000, 1))
    print("[measure] 物体中心(基座系): %s mm" % np.round(center_B * 1000, 1))

    # 标注：把 8 个包围盒角点投影回图像
    vis = bgr.copy()
    corners_G = np.array([[x, y, z] for x in (mn[0], mx[0])
                          for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
    corners_B = (T_BG[:3, :3] @ corners_G.T).T + T_BG[:3, 3]
    corners_C = (np.linalg.inv(T_BC)[:3, :3] @ corners_B.T).T + np.linalg.inv(T_BC)[:3, 3]
    uvs = (K @ corners_C.T).T
    uvs = uvs[:, :2] / uvs[:, 2:3]
    for u, v in uvs:
        if 0 <= u < w and 0 <= v < h:
            cv2.circle(vis, (int(round(u)), int(round(v))), 4, (0, 0, 255), -1)
    txt = "%.0f x %.0f x %.0f mm" % tuple(dims)
    cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.save, vis)
    print("[measure] 标注图:", args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
