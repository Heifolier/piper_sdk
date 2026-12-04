#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第三视角外参标定（最终采用方案）：红色标记 + 基座角点 PnP。

腕部相机(RGB-D+手眼)给出 70 个板角点的基座坐标，第三视角检测像素，
用 solvePnP 求第三相机位姿；棋盘 180° 歧义用红片投影挑选。

用法：python3 tools/extrinsic_calib_marker.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/wjh/handeye_calibration")
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import yaml  # noqa: E402

from calibration.chessboard import detect, object_points, reverse_order  # noqa: E402
from drivers.depth_camera import DepthCamera  # noqa: E402
from drivers.orbbec_camera import OrbbecCamera  # noqa: E402
from drivers.piper_robot import PiperRobot  # noqa: E402
from vision.geometry import load_handeye, robot_state_to_base  # noqa: E402

BOARD = (10, 7)
SQ = 0.030


def red_centroid(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 90, 80), (12, 255, 255)) | \
        cv2.inRange(hsv, (165, 90, 80), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 80:
        return None
    M = cv2.moments(c)
    return (M["m10"] / M["m00"], M["m01"] / M["m00"], float(cv2.contourArea(c)))


def main() -> None:
    T_EC = load_handeye(ROOT / "results" / "handeye.yaml")
    objp = object_points(SQ, BOARD).astype(np.float64)
    t_E = np.asarray(yaml.safe_load(open(ROOT / "configs" / "tool_offset.yaml"))
                     ["tool_offset_end_mm"], dtype=float) / 1000.0

    cw = DepthCamera(640, 480, 30, serial="CC1Z862006E")
    iw = cw.start()
    fw = None
    for _ in range(15):
        r = cw.read(timeout=1.5)
        if r is not None:
            fw = r
            break
    cw.stop()
    bw, depth_w = fw[0], fw[1]
    K_w = np.array([[iw.fx, 0, iw.cx], [0, iw.fy, iw.cy], [0, 0, 1.0]])
    d_w = np.array([iw.k1, iw.k2, iw.p1, iw.p2, iw.k3])

    ce = OrbbecCamera(640, 480, 30, serial="CC1V862001H")
    ie = ce.start()
    be = None
    for _ in range(15):
        f = ce.read(timeout=1.5)
        if f is not None:
            be = f.bgr
            break
    ce.stop()
    K_e = np.array([[ie.fx, 0, ie.cx], [0, ie.fy, ie.cy], [0, 0, 1.0]])
    d_e = np.array([ie.k1, ie.k2, ie.p1, ie.p2, ie.k3])

    arm = PiperRobot(can="can1")
    arm.start()
    time.sleep(0.8)
    st = arm.state()
    arm.stop()
    T_BE = robot_state_to_base(st)

    okw, corners_w, metaw = detect(bw, BOARD)
    oke, corners_e, metae = detect(be, BOARD)
    print("板检测: 腕部 %s/70, 第三视角 %s/70" % (metaw.get("n"), metae.get("n")))
    if not (okw and oke):
        return

    # 腕部：板位姿 -> 角点基座坐标
    okp, rvec, tvec = cv2.solvePnP(objp, corners_w, K_w, d_w, flags=cv2.SOLVEPNP_ITERATIVE)
    R, _ = cv2.Rodrigues(rvec)
    T_CwG = np.eye(4)
    T_CwG[:3, :3] = R
    T_CwG[:3, 3] = np.asarray(tvec).reshape(3)
    T_BG = T_BE @ (T_EC @ T_CwG)
    pts_B = (T_BG[:3, :3] @ objp.T).T + T_BG[:3, 3]
    print("T_BG 平移:", np.round(T_BG[:3, 3] * 1000, 1), "mm")
    print("板在基座的 z 范围: %.1f ~ %.1f mm" % (pts_B[:, 2].min() * 1000, pts_B[:, 2].max() * 1000))

    # 红片基座位置（腕部深度）
    red_w = red_centroid(bw)
    p_marker_B = None
    if red_w is not None:
        u, v = int(round(red_w[0])), int(round(red_w[1]))
        patch = depth_w[max(0, v - 4):v + 5, max(0, u - 4):u + 5].astype(float)
        valid = patch[patch > 0]
        if valid.size:
            pts = cv2.undistortPoints(np.array([[[red_w[0], red_w[1]]]]), K_w, d_w)
            z = float(np.median(valid)) / 1000.0
            p_C = np.array([pts[0, 0, 0] * z, pts[0, 0, 1] * z, z])
            p_marker_B = (T_BE[:3, :3] @ (T_EC[:3, :3] @ p_C + T_EC[:3, 3]) + T_BE[:3, 3])
            print("红片基座位置(腕部深度): %s mm" % np.round(p_marker_B * 1000, 1))

    red_e = red_centroid(be)
    print("第三视角红片像素:", None if red_e is None else tuple(round(v) for v in red_e[:2]))

    # 两个歧义候选：正常顺序 / 反序
    best = None
    for name, ce_corners in (("正常", corners_e.reshape(-1, 2)),
                             ("反序", reverse_order(corners_e).reshape(-1, 2))):
        ok, rvec2, tvec2 = cv2.solvePnP(pts_B, ce_corners.reshape(-1, 1, 2), K_e, d_e,
                                        flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        R2, _ = cv2.Rodrigues(rvec2)
        T_C2B = np.eye(4)
        T_C2B[:3, :3] = R2
        T_C2B[:3, 3] = np.asarray(tvec2).reshape(3)
        T_BC2 = np.linalg.inv(T_C2B)
        # 重投影
        proj, _ = cv2.projectPoints(pts_B, rvec2, tvec2, K_e, d_e)
        reproj = float(np.linalg.norm(proj.reshape(-1, 2) - ce_corners, axis=1).mean())
        # 红片一致性
        good = None
        if p_marker_B is not None and red_e is not None:
            pm, _ = cv2.projectPoints(p_marker_B.reshape(1, 3), rvec2, tvec2, K_e, d_e)
            d_px = float(np.linalg.norm(pm.reshape(2) - np.array(red_e[:2])))
            good = d_px
        print("候选 %s: 相机位置 %s mm, 重投影 %.2f px, 红片偏差 %s px" % (
            name, np.round(T_BC2[:3, 3] * 1000, 0), reproj,
            "无" if good is None else "%.1f" % good))
        score = good if good is not None else reproj
        if best is None or score < best[0]:
            best = (score, name, T_BC2, reproj, good, T_C2B)

    if best is None:
        print("两个候选都失败")
        return
    score, name, T_BC2, reproj, good, T_C2B = best
    print("选中: %s" % name)

    # 用红片做独立验证（把红片像素投影）
    vis = be.copy()
    if p_marker_B is not None:
        pm, _ = cv2.projectPoints(p_marker_B.reshape(1, 3), cv2.Rodrigues(T_C2B[:3, :3])[0],
                                  T_C2B[:3, 3].reshape(3, 1), K_e, d_e)
        cv2.drawMarker(vis, (int(pm[0, 0, 0]), int(pm[0, 0, 1])), (255, 0, 0),
                       cv2.MARKER_CROSS, 24, 2)
    if red_e is not None:
        cv2.circle(vis, (int(red_e[0]), int(red_e[1])), 10, (0, 255, 0), 2)
    cv2.imwrite("/tmp/ext2_verify.jpg", vis)

    out = {
        "T_B_C2": T_BC2.tolist(),
        "T_B_G": T_BG.tolist(),
        "source": "pnp_on_base_corners",
        "reproj_mean_px": reproj,
        "marker_px_error": good,
        "wrist_pose_mm_deg": [st.x_mm, st.y_mm, st.z_mm, st.rx_deg, st.ry_deg, st.rz_deg],
        "camera_serial": "CC1V862001H",
        "note": "P_base = T_B_C2 @ P_cam",
    }
    with open(ROOT / "results" / "extrinsic_third.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(out, fh, allow_unicode=True, sort_keys=False)
    print("已写入 results/extrinsic_third.yaml")


if __name__ == "__main__":
    main()
