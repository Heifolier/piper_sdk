#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用已完成的标定采集数据 + 第三视角相机当前画面，算第三视角相机外参（不动机械臂）。

思路：
  1. 从手眼标定会话（36 个关键帧）反算「标定板在基座系的位姿」T_B_G
     （每帧：T_BE @ T_EC @ T_CG，取平均，并给出散布作为质量指标）
  2. 拍第三视角相机当前画面，检测标定板 -> T_C2_G
  3. 外参 T_B_C2 = T_B_G @ inv(T_C2_G)

前提：标定板在标定之后没有移动过（今天只放了盒子又拿走，板没动）。

用法：
    python3 tools/extrinsic_from_session.py \
        --session data/sessions/calib_piper_01 \
        --ext-serial CC1V862001H
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BOARD = (10, 7)
SQUARE_M = 0.030


def rpy_zyx_to_matrix(rx, ry, rz):
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def main() -> int:
    ap = argparse.ArgumentParser(description="第三视角外参（用标定会话的板位姿）")
    ap.add_argument("--session", default=str(ROOT / "data" / "sessions" / "calib_piper_01"))
    ap.add_argument("--ext-serial", default="CC1V862001H")
    ap.add_argument("--handeye", default=str(ROOT / "results" / "handeye.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "extrinsic_third.yaml"))
    args = ap.parse_args()

    import cv2
    import yaml

    from calibration.chessboard import detect, object_points
    from vision.geometry import load_handeye

    sess = Path(args.session)
    samples = json.loads((sess / "keyframes" / "samples.json").read_text())
    intr = yaml.safe_load((sess / "camera_intrinsics.yaml").read_text())
    K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1.0]])
    dist = np.array([intr["k1"], intr["k2"], intr["p1"], intr["p2"], intr["k3"]], dtype=float)
    T_EC = load_handeye(args.handeye)
    objp = object_points(SQUARE_M, BOARD).astype(np.float64)

    TBG_list = []
    for s in samples:
        cpath = sess / s["corners_file"]
        if not cpath.is_file():
            continue
        data = json.loads(cpath.read_text())
        corners = np.asarray(data["corners"], dtype=np.float64).reshape(-1, 1, 2)
        if len(corners) != BOARD[0] * BOARD[1]:
            continue
        ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        R_CG, _ = cv2.Rodrigues(rvec)
        T_CG = np.eye(4)
        T_CG[:3, :3] = R_CG
        T_CG[:3, 3] = np.asarray(tvec).reshape(3)
        ep = s["robot"]["end_pose"]
        T_BE = np.eye(4)
        T_BE[:3, :3] = rpy_zyx_to_matrix(ep["rx_deg"], ep["ry_deg"], ep["rz_deg"])
        T_BE[:3, 3] = np.array([ep["x_mm"], ep["y_mm"], ep["z_mm"]], dtype=float) / 1000.0
        TBG_list.append(T_BE @ T_EC @ T_CG)

    if not TBG_list:
        print("[extrinsic] 会话里没有可用的关键帧角点")
        return 2

    t_mean = np.mean([T[:3, 3] for T in TBG_list], axis=0)
    R_sum = np.mean([T[:3, :3] for T in TBG_list], axis=0)
    U, _S, Vt = np.linalg.svd(R_sum)
    R_mean = U @ Vt
    if np.linalg.det(R_mean) < 0:
        R_mean[:, -1] *= -1
    T_BG = np.eye(4)
    T_BG[:3, :3] = R_mean
    T_BG[:3, 3] = t_mean
    spreads = [np.linalg.norm(T[:3, 3] - t_mean) * 1000 for T in TBG_list]
    rot_spreads = [rot_angle_deg(R_mean.T @ T[:3, :3]) for T in TBG_list]
    print("[extrinsic] 用 %d 个关键帧反算板位姿：位置散布 max %.2f mm，姿态散布 max %.2f deg" % (
        len(TBG_list), max(spreads), max(rot_spreads)))
    print("[extrinsic] 板在基座系: %s mm" % np.round(t_mean * 1000, 1))

    # 第三视角相机当前画面
    from drivers.orbbec_camera import OrbbecCamera
    cam = OrbbecCamera(width=640, height=480, fps=30, serial=args.ext_serial)
    try:
        ie = cam.start()
        frame = None
        for _ in range(15):
            f = cam.read(timeout=1.5)
            if f is not None:
                frame = f.bgr
                break
    finally:
        cam.stop()
    if frame is None:
        print("[extrinsic] 第三视角相机取帧失败")
        return 3
    K_e = np.array([[ie.fx, 0, ie.cx], [0, ie.fy, ie.cy], [0, 0, 1.0]])
    d_e = np.array([ie.k1, ie.k2, ie.p1, ie.p2, ie.k3], dtype=float)
    ok, corners, meta = detect(frame, BOARD)
    if ok and corners is not None:
        # 标定会话里存的角点顺序与 detect() 相反（实测），统一成会话约定
        corners = corners[::-1].copy()
    if not ok or corners is None:
        print("[extrinsic] 第三视角看不到完整标定板（角点 %s/70）" % meta.get("n"))
        cv2.imwrite(str(ROOT / "debug" / "ext_view.jpg"), frame)
        print("[extrinsic] 已存 debug/ext_view.jpg 供检查")
        return 4
    okp, rvec, tvec = cv2.solvePnP(objp, corners, K_e, d_e, flags=cv2.SOLVEPNP_ITERATIVE)
    if not okp:
        print("[extrinsic] 第三视角 PnP 失败")
        return 4
    R_C2G, _ = cv2.Rodrigues(rvec)
    T_C2G = np.eye(4)
    T_C2G[:3, :3] = R_C2G
    T_C2G[:3, 3] = np.asarray(tvec).reshape(3)
    T_BC2 = T_BG @ np.linalg.inv(T_C2G)

    # 自检：板中心投影回第三相机
    center = T_BG[:3, 3] + T_BG[:3, :3] @ np.array([0.135, 0.105, 0.0])  # 板中心(基座)
    p_c2 = np.linalg.inv(T_BC2) @ np.concatenate([center, [1.0]])
    uv = K_e @ (p_c2[:3] / p_c2[2])
    print("[extrinsic] 自检：板中心(基座) %s mm -> 第三相机像素 (%.0f, %.0f)" % (
        np.round(center * 1000, 1), uv[0], uv[1]))

    rpy = np.degrees([np.arctan2(T_BC2[2, 1], T_BC2[2, 2]),
                      -np.arcsin(np.clip(T_BC2[2, 0], -1, 1)),
                      np.arctan2(T_BC2[1, 0], T_BC2[0, 0])])
    print("[extrinsic] 第三相机->基座 平移 %s mm, RPY %s deg" % (
        np.round(T_BC2[:3, 3] * 1000, 1), np.round(rpy, 2)))

    out = {
        "T_B_C2": T_BC2.tolist(),
        "board_T_B_G": T_BG.tolist(),
        "board_pose_spread_mm": float(max(spreads)),
        "board_pose_rot_spread_deg": float(max(rot_spreads)),
        "source": "session_keyframes+ext_detection",
        "session": str(sess),
        "camera_serial": args.ext_serial,
        "note": "P_base = T_B_C2 @ P_cam（第三视角相机系 -> 基座系，米）",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "debug").mkdir(exist_ok=True)
    cv2.imwrite(str(ROOT / "debug" / "ext_board_detect.jpg"), frame)
    with open(args.out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(out, fh, allow_unicode=True, sort_keys=False)
    print("[extrinsic] 已写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
