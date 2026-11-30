#!/usr/bin/env python3
"""最小可用三维定位（当前现场：灰黑泡沫方块 + 棕色纸箱），供抓取 demo 使用。

不依赖 vision.pipeline（并行开发中），只用已验证的 drivers + vision.geometry：
    像素 + 对齐深度 -> 相机系 -> 基座系（T_BE · E_T_C）

输出 JSON：
    block: top_xyz_m / center_px / bbox / size_mm / min_width_mm / score
    box:   center_xyz_m / top_z_m / score
    capture_pose: 采集时的机械臂位姿（用于复核）

用法：
    python3 scripts/quick_locate.py            # 打印 JSON
    python3 scripts/quick_locate.py --save-dir debug/quick_locate
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _base_points(depth_mm, K, dist, T_BE, T_EC, mask):
    """mask 内所有有效深度像素 -> 基座系点云 (N,3) 米 + 像素坐标 (N,2)。"""
    from vision.geometry import deproject, to_base

    vs, us = np.nonzero(mask)
    d = depth_mm[vs, us].astype(np.float64)
    ok = d > 0
    vs, us, d = vs[ok], us[ok], d[ok]
    if d.size == 0:
        return np.zeros((0, 3)), np.zeros((0, 2))
    # 去畸变 + 反投影（向量化）
    pts = np.stack([us, vs], axis=1).reshape(-1, 1, 2).astype(np.float64)
    if dist is not None:
        pts = cv2.undistortPoints(pts, K, np.asarray(dist, dtype=np.float64).reshape(-1, 1))
    xn = pts.reshape(-1, 2)[:, 0]
    yn = pts.reshape(-1, 2)[:, 1]
    Z = d / 1000.0
    P_C = np.stack([xn * Z, yn * Z, Z], axis=1)
    T_BC = np.asarray(T_BE, dtype=np.float64) @ np.asarray(T_EC, dtype=np.float64)
    P_B = (T_BC[:3, :3] @ P_C.T).T + T_BC[:3, 3]
    return P_B, np.stack([us, vs], axis=1)


def find_block(bgr, depth_mm, K, dist, T_BE, T_EC, box_mask=None):
    """深色低反射方块：按灰度阈值分割，取最大轮廓，用最靠近相机的表面（顶面）定位。"""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = np.zeros((h, w), np.uint8)
    mask[gray < 95] = 255
    # 排除画面底部（夹爪手指）
    mask[int(h * 0.80):, :] = 0
    # 排除纸箱区域（纸箱上有深色 logo/阴影，会被误检成方块）
    if box_mask is not None:
        dil = cv2.dilate(box_mask, np.ones((15, 15), np.uint8))
        mask[dil > 0] = 0
    # 强开运算：去掉细线缆（线宽仅几像素），保留方块这种实体块
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # 白板区域约束：物体必须落在明亮低饱和的工作台面（白板）内
    hsv2 = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    bright = ((hsv2[:, :, 2] > 150) & (hsv2[:, :, 1] < 70)).astype(np.uint8) * 255
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    _bc, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if _bc:
        _big = max(_bc, key=cv2.contourArea)
        board = np.zeros_like(bright)
        cv2.drawContours(board, [_big], -1, 255, -1)
        board = cv2.erode(board, np.ones((9, 9), np.uint8))
        mask[board == 0] = 0
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {"ok": False, "reason": "no dark contour"}, mask
    # 候选筛选：形状 + **物理约束**（反投影后 z 在桌面上方、水平距离在臂展内）
    # 这一步能排除线缆/远处桌面/箱子阴影/夹爪手指等绝大多数误检。
    best, best_score = None, 0.0
    for cc in cnts:
        area = float(cv2.contourArea(cc))
        if not (900.0 <= area <= 40000.0):
            continue
        x0, y0, w0, h0 = cv2.boundingRect(cc)
        if y0 + h0 >= h - 2:          # 触到底边 = 夹爪手指
            continue
        rect = cv2.minAreaRect(cc)
        rw, rh = rect[1]
        if rw < 8 or rh < 8:
            continue
        fill = area / float(max(rw * rh, 1.0))
        if fill < 0.45:
            continue
        cm = np.zeros_like(mask)
        cv2.drawContours(cm, [cc], -1, 255, -1)
        P_B, _uv = _base_points(depth_mm, K, dist, T_BE, T_EC, cm)
        if len(P_B) < 120:
            continue
        z = P_B[:, 2]
        top_z = float(np.percentile(z, 90))
        # 物体应立在桌面上方（桌面 z≈0），且高点 z 在 25~140mm（方块高约 53mm）
        if not (0.025 <= top_z <= 0.14):
            continue
        # 水平距离在 PiPER X 臂展内（600mm），且不在基座正下方过近处
        rng = float(np.percentile(np.linalg.norm(P_B[:, :2], axis=1), 90))
        if not (0.10 <= rng <= 0.65):
            continue
        # 尺寸合理性：方块高约 50mm、两面 40~160mm；排除阴影薄片/线缆
        ext = (P_B.max(axis=0) - P_B.min(axis=0)) * 1000.0
        h_mm = float(ext[2])
        side_min = float(min(ext[0], ext[1]))
        if not (18.0 <= h_mm <= 95.0):
            continue
        if not (25.0 <= side_min <= 170.0):
            continue
        if len(P_B) < 400:
            continue
        sc = fill * min(1.0, area / 3000.0) * (1.0 if top_z >= 0.035 else 0.5)
        if sc > best_score:
            best, best_score = cc, sc
    if best is None:
        return {"ok": False, "reason": "no physically plausible dark block"}, mask
    c = best
    area = float(cv2.contourArea(c))
    cmask = np.zeros_like(mask)
    cv2.drawContours(cmask, [c], -1, 255, -1)
    x, y, bw, bh = cv2.boundingRect(c)

    P_B, uv = _base_points(depth_mm, K, dist, T_BE, T_EC, cmask)
    if len(P_B) < 50:
        return {"ok": False, "reason": "too few valid depth"}, mask
    # 顶面 = 基座 z 最高的那部分点（抓取用顶面中心）
    z = P_B[:, 2]
    top_thr = np.percentile(z, 88)
    top = P_B[z >= top_thr]
    center = top.mean(axis=0)
    # 尺寸估计（轴对齐包围盒）
    size_mm = (P_B.max(axis=0) - P_B.min(axis=0)) * 1000.0
    min_width = float(min(size_mm[0], size_mm[1]))
    score = min(1.0, len(P_B) / 1500.0)
    return {
        "ok": True,
        "top_xyz_m": [float(center[0]), float(center[1]), float(center[2])],
        "center_px": [int((x + bw / 2)), int((y + bh / 2))],
        "bbox_xywh": [int(x), int(y), int(bw), int(bh)],
        "size_mm": [float(v) for v in size_mm],
        "min_width_mm": min_width,
        "n_points": int(len(P_B)),
        "score": float(score),
    }, cmask


def find_box(bgr, depth_mm, K, dist, T_BE, T_EC, block_mask):
    """棕色纸箱：HSV 分割，箱口中心用「箱沿最高点云」的质心，箱沿顶高用高分位 z。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([5, 40, 40]), np.array([35, 255, 230]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {"ok": False, "reason": "no brown contour"}, mask
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 3000:
        return {"ok": False, "reason": "brown area too small"}, mask
    bmask = np.zeros_like(mask)
    cv2.drawContours(bmask, [c], -1, 255, -1)
    x, y, bw, bh = cv2.boundingRect(c)
    _P, _uv = _base_points(depth_mm, K, dist, T_BE, T_EC, bmask)
    if len(_P) < 200:
        return {"ok": False, "reason": "box depth too sparse"}, mask
    _rim = float(np.percentile(_P[:, 2], 92))
    _rng = float(np.percentile(np.linalg.norm(_P[:, :2], axis=1), 90))
    if not (0.06 <= _rim <= 0.30) or not (0.10 <= _rng <= 0.60):
        return {"ok": False, "reason": f"box rim implausible (z={_rim*1000:.0f}mm r={_rng*1000:.0f}mm)"}, mask

    P_B, uv = _base_points(depth_mm, K, dist, T_BE, T_EC, bmask)
    if len(P_B) < 200:
        return {"ok": False, "reason": "too few box points"}, mask
    z = P_B[:, 2]
    rim_z = float(np.percentile(z, 92))
    rim = P_B[z >= rim_z - 0.012]  # 箱沿附近 12mm 的点
    center = rim.mean(axis=0)
    return {
        "ok": True,
        "center_xyz_m": [float(center[0]), float(center[1]), float(rim_z)],
        "top_z_m": rim_z,
        "bbox_xywh": [int(x), int(y), int(bw), int(bh)],
        "n_points": int(len(P_B)),
        "score": float(min(1.0, len(P_B) / 6000.0)),
    }, bmask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-dir", default="debug/quick_locate")
    ap.add_argument("--handeye", default="results/handeye.yaml")
    args = ap.parse_args()

    from drivers.depth_camera import DepthCamera
    from drivers.piper_robot import PiperRobot
    from vision.geometry import load_handeye, robot_state_to_base

    T_EC = load_handeye(args.handeye)
    cam = DepthCamera(640, 480, 30)
    intr = cam.start()
    arm = PiperRobot(can="can0", poll_hz=200)
    arm.start()
    try:
        bgr, depth_mm, host_ns = cam.read(timeout=2.0)
        st = arm.state()
        T_BE = robot_state_to_base(st)
        K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]])
        dist = None
        if any(abs(v) > 1e-9 for v in (intr.k1, intr.k2, intr.p1, intr.p2)):
            dist = np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3], dtype=np.float64)

        box, xmask = find_box(bgr, depth_mm, K, dist, T_BE, T_EC, None)
        block, bmask = find_block(bgr, depth_mm, K, dist, T_BE, T_EC, xmask)

        out = {
            "block": block,
            "box": box,
            "capture_pose": {"x_mm": st.x_mm, "y_mm": st.y_mm, "z_mm": st.z_mm,
                             "rx_deg": st.rx_deg, "ry_deg": st.ry_deg, "rz_deg": st.rz_deg},
            "intrinsics": {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy},
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))

        os.makedirs(args.save_dir, exist_ok=True)
        cv2.imwrite(os.path.join(args.save_dir, "color.jpg"), bgr)
        vis = bgr.copy()
        vis[bmask > 0] = (0.6 * vis[bmask > 0] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
        vis[xmask > 0] = (0.75 * vis[xmask > 0] + 0.25 * np.array([0, 128, 255])).astype(np.uint8)
        if block.get("ok") and block.get("center_px"):
            cv2.circle(vis, tuple(block["center_px"]), 6, (0, 255, 0), 2)
        if box.get("ok"):
            bx, by, bw2, bh2 = box["bbox_xywh"]
            cv2.rectangle(vis, (bx, by), (bx + bw2, by + bh2), (0, 128, 255), 2)
        cv2.imwrite(os.path.join(args.save_dir, "overlay.jpg"), vis)
        with open(os.path.join(args.save_dir, "scene.json"), "w") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
        print(f"[quick_locate] saved to {args.save_dir}")
    finally:
        arm.stop()
        cam.stop()
    return 0 if (block.get("ok") or box.get("ok")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
