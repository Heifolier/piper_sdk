#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第三视角相机外参标定（相机 ↔ 机械臂基座）。

原理：
  1. 标定板固定不动；腕部相机（已手眼标定）看到板 -> 板在基座系的位姿 T_B_G
  2. 同一时刻第三视角相机也看到板 -> 板在第三相机系的位姿 T_C2_G
  3. 外参 T_B_C2 = T_B_G @ inv(T_C2_G)
  多个机械臂姿态取平均可提高精度、并给出残差。

用法：
    python3 tools/extrinsic_calib.py --can can1
    python3 tools/extrinsic_calib.py --can can1 --poses "400,0,450;350,-40,470;420,-60,430"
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

BOARD = (10, 7)
SQUARE_M = 0.030


def rpy_zyx_to_matrix(rx, ry, rz):
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def board_pose(bgr, K, dist):
    """检测标定板并返回 T_C_G（板 -> 相机，米）；失败返回 None。"""
    import cv2

    from calibration.chessboard import detect, object_points

    ok, corners, meta = detect(bgr, BOARD)
    if not ok or corners is None:
        return None, meta
    objp = object_points(SQUARE_M, BOARD).astype(np.float64)
    okp, rvec, tvec = cv2.solvePnP(objp, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not okp:
        return None, meta
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tvec, dtype=float).reshape(3)
    return T, meta


def rot_angle_deg(R):
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def main() -> int:
    ap = argparse.ArgumentParser(description="第三视角相机外参标定")
    ap.add_argument("--can", default=None)
    ap.add_argument("--wrist-serial", default=None)
    ap.add_argument("--ext-serial", default=None)
    ap.add_argument("--poses", default=None,
                    help='机械臂位姿列表 "x,y,z;x,y,z"（mm，保持当前姿态）；不给则只测当前位姿')
    ap.add_argument("--handeye", default=str(ROOT / "results" / "handeye.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "extrinsic_third.yaml"))
    ap.add_argument("--speed", type=int, default=8)
    args = ap.parse_args()

    import yaml

    from drivers.orbbec_camera import OrbbecCamera
    from drivers.piper_robot import PiperRobot
    from vision.geometry import load_handeye, robot_state_to_base

    can = args.can or os.environ.get("PIPER_CAN") or "can1"
    wrist_serial = args.wrist_serial or os.environ.get("ORBBEC_SERIAL") or "CC1Z862006E"
    ext_serial = args.ext_serial or "CC1V862001H"

    T_EC = load_handeye(args.handeye)
    cmd = None
    poses = []
    if args.poses:
        poses = [[float(v) for v in p.split(",")] for p in args.poses.split(";") if p.strip()]
    arm = PiperRobot(can=can, poll_hz=200)
    arm.start()

    # 两路相机同时打开（彩色）
    cam_w = OrbbecCamera(width=640, height=480, fps=30, serial=wrist_serial)
    cam_e = OrbbecCamera(width=640, height=480, fps=30, serial=ext_serial)
    try:
        intr_w = cam_w.start()
        intr_e = cam_e.start()
    except Exception as exc:  # noqa: BLE001
        print("[extrinsic] 相机打开失败: " + str(exc)[:160])
        cam_w.stop()
        arm.stop()
        return 1

    K_w = np.array([[intr_w.fx, 0, intr_w.cx], [0, intr_w.fy, intr_w.cy], [0, 0, 1.0]])
    d_w = np.array([intr_w.k1, intr_w.k2, intr_w.p1, intr_w.p2, intr_w.k3], dtype=float)
    K_e = np.array([[intr_e.fx, 0, intr_e.cx], [0, intr_e.fy, intr_e.cy], [0, 0, 1.0]])
    d_e = np.array([intr_e.k1, intr_e.k2, intr_e.p1, intr_e.p2, intr_e.k3], dtype=float)

    def grab(cam, K, dist, name):
        frame = None
        for _ in range(15):
            f = cam.read(timeout=1.5)
            if f is not None:
                frame = f.bgr
                break
        if frame is None:
            print("  [%s] 取帧失败" % name)
            return None, None
        T, meta = board_pose(frame, K, dist)
        if T is None:
            print("  [%s] 标定板检测失败（角点 %s/70，需完整可见）" % (name, meta.get("n")))
            return None, meta
        return T, meta

    TBG_list, TCGe_list = [], []
    try:
        if poses:
            from robot import PiperCommander, recover_joint_limits

            arm.stop()
            cmd = PiperCommander(config=str(ROOT / "configs" / "robot_control.yaml"), can=can)
            cmd.connect()
            cmd.reset_abort()
            cmd.enable()
            try:
                recover_joint_limits(cmd, speed=5)
            except Exception:  # noqa: BLE001
                pass
            cmd.hold(seconds=0.4, speed=args.speed)
            for pose in poses:
                st0 = cmd.read_state()
                cmd.reset_abort()
                cmd.move_pose_servo(pose[0], pose[1], pose[2],
                                    st0.rx_deg, st0.ry_deg, st0.rz_deg, speed_percent=args.speed)
                import time as _t
                _t.sleep(0.5)
                st = cmd.read_state()
                if st is None:
                    continue
                T_BE = robot_state_to_base(st)
                T_wg, _ = grab(cam_w, K_w, d_w, "腕部")
                T_eg, _ = grab(cam_e, K_e, d_e, "第三视角")
                if T_wg is None or T_eg is None:
                    print("  pose %s 跳过" % pose)
                    continue
                T_BG = T_BE @ (T_EC @ T_wg)
                TBG_list.append(T_BG)
                TCGe_list.append(T_eg)
                print("  pose %s -> 板在基座: %s mm" % (
                    pose, np.round(T_BG[:3, 3] * 1000, 1)))
            cmd.standby()
        else:
            st = arm.state()
            if st is None:
                print("[extrinsic] 读不到机械臂状态")
                return 1
            T_BE = robot_state_to_base(st)
            T_wg, _ = grab(cam_w, K_w, d_w, "腕部")
            T_eg, _ = grab(cam_e, K_e, d_e, "第三视角")
            if T_wg is not None and T_eg is not None:
                TBG_list.append(T_BE @ (T_EC @ T_wg))
                TCGe_list.append(T_eg)
    finally:
        cam_w.stop()
        cam_e.stop()
        arm.stop()
        if cmd is not None:
            try:
                cmd.close(standby=False)
            except Exception:  # noqa: BLE001
                pass

    if not TBG_list:
        print("[extrinsic] 没有有效样本（两台相机要同时看到完整标定板）")
        return 2

    # 平均板在基座系的位姿（旋转用简单正交化平均）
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

    # 第三相机系下的板位姿（板静止、第三相机固定 -> 应一致）
    T_C2G = TCGe_list[0]
    T_BC2 = T_BG @ np.linalg.inv(T_C2G)

    e_spread = [np.linalg.norm(T[:3, 3] - T_C2G[:3, 3]) * 1000 for T in TCGe_list]
    print()
    print("[extrinsic] 样本数: %d" % len(TBG_list))
    print("[extrinsic] 板在基座系位置: %s mm（样本散布 max %.2f mm）" % (
        np.round(t_mean * 1000, 1), max(spreads) if spreads else 0.0))
    print("[extrinsic] 板在第三相机系位置散布 max %.2f mm" % (max(e_spread) if e_spread else 0.0))
    print("[extrinsic] 第三相机 -> 基座: 平移 %s mm" % np.round(T_BC2[:3, 3] * 1000, 1))
    print("[extrinsic] 旋转（RPY 近似）: r=%.2f p=%.2f y=%.2f deg" % (
        np.degrees(np.arctan2(T_BC2[2, 1], T_BC2[2, 2])),
        np.degrees(-np.arcsin(np.clip(T_BC2[2, 0], -1, 1))),
        np.degrees(np.arctan2(T_BC2[1, 0], T_BC2[0, 0]))))

    out = {
        "T_B_C2": T_BC2.tolist(),               # 第三相机 -> 基座（4x4，米）
        "T_B_G": T_BG.tolist(),                 # 板 -> 基座
        "n_samples": len(TBG_list),
        "board_pose_spread_mm": float(max(spreads) if spreads else 0.0),
        "board_pose_rot_spread_deg": float(max(rot_spreads) if rot_spreads else 0.0),
        "camera_serial": ext_serial,
        "calibrated_at": __import__("datetime").datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "note": "T_B_C2 把第三视角相机系点变到基座系；P_base = T_B_C2 @ P_cam",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(out, fh, allow_unicode=True, sort_keys=False)
    print("[extrinsic] 已写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
