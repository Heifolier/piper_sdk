#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机器人原子操作（供 Agent 闭环调用，每个子命令只做一件事）。

子命令：
  pose                      读当前法兰位姿/夹爪/状态
  look --cam wrist|ext      拍一张图并保存（返回路径）
  locate --pixel U V        腕部 RGB-D 像素 -> 基座坐标（mm）
  plan --pixel U V          根据像素算出 接近/抓取/抬升 三个法兰位姿（不运动）
  move --x --y --z [--rpy rx ry rz] [--speed N]   移动到法兰位姿
  grip --cmd open|close [--effort N]
  park [--x --y --z]        移到安全位（默认 120,250,300，保持当前姿态）
  verify --cam ext --pixel U V   第三视角像素 -> 基座坐标

全部输出单行 JSON（方便 Agent 解析），图像另存 debug/ 下。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DBG = ROOT / "debug"
DBG.mkdir(exist_ok=True)


def out(**kw) -> None:
    print(json.dumps(kw, ensure_ascii=False, allow_nan=False))


def rpy_zyx_to_matrix(rx, ry, rz):
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _arm():
    from drivers.piper_robot import PiperRobot

    can = os.environ.get("PIPER_CAN") or "can1"
    r = PiperRobot(can=can, poll_hz=200)
    r.start()
    time.sleep(0.6)
    return r


def _state_json(st):
    return dict(
        pose=[round(st.x_mm, 2), round(st.y_mm, 2), round(st.z_mm, 2),
              round(st.rx_deg, 2), round(st.ry_deg, 2), round(st.rz_deg, 2)],
        gripper_mm=round(st.gripper_mm, 2) if st.gripper_mm is not None else None,
        arm_status=hex(int(st.arm_status)),
    )


def cmd_reset(_a) -> int:
    """清除机械臂 0x04 限位锁定（ResetPiper）。"""
    from piper_sdk import C_PiperInterface_V2

    can = os.environ.get("PIPER_CAN") or "can1"
    p = C_PiperInterface_V2(can_name=can)
    p.ConnectPort(piper_init=False)
    time.sleep(0.8)
    before = p.GetArmStatus().arm_status.arm_status
    try:
        p.ResetPiper()
    except Exception as exc:  # noqa: BLE001
        out(ok=False, error="ResetPiper 失败: " + str(exc)[:100])
        return 1
    time.sleep(2.0)
    after = p.GetArmStatus().arm_status.arm_status
    out(ok=True, before=hex(before), after=hex(after))
    return 0


def cmd_pose(_a) -> int:
    arm = _arm()
    try:
        st = arm.state()
    finally:
        arm.stop()
    out(ok=True, **_state_json(st))
    return 0


def _open_cam(cam_name: str):
    serial = ("CC1Z862006E" if cam_name == "wrist" else "CC1V862001H")
    if cam_name == "wrist":
        from drivers.depth_camera import DepthCamera

        cam = DepthCamera(640, 480, 30, serial=serial)
        intr = cam.start()
        r = cam.read(timeout=3.0)
        cam.stop()
        return r[0], r[1], intr
    from drivers.orbbec_camera import OrbbecCamera

    cam = OrbbecCamera(640, 480, 30, serial=serial)
    intr = cam.start()
    frame = None
    for _ in range(10):
        f = cam.read(timeout=1.5)
        if f is not None:
            frame = f.bgr
            break
    cam.stop()
    return frame, None, intr


def cmd_look(a) -> int:
    import cv2

    img, depth, _intr = _open_cam(a.cam)
    if img is None:
        out(ok=False, error="取帧失败")
        return 1
    p = DBG / ("look_%s.jpg" % a.cam)
    cv2.imwrite(str(p), img)
    out(ok=True, cam=a.cam, image=str(p), size=list(img.shape[:2]))
    return 0


def _cam_geometry(cam_name="wrist"):
    from vision.geometry import load_handeye

    return load_handeye(ROOT / "results" / "handeye.yaml")


def _tool_offset():
    import yaml

    d = yaml.safe_load(open(ROOT / "configs" / "tool_offset.yaml"))
    return np.asarray(d["tool_offset_end_mm"], dtype=float)


def _pixel_to_base_wrist(u, v, z_off_mm=0.0):
    """腕部相机像素 -> 基座坐标（mm）。返回 (p_base_mm, depth_mm, T_BE)."""
    from vision.geometry import pixel_to_base, robot_state_to_base

    arm = _arm()
    try:
        st = arm.state()
    finally:
        arm.stop()
    T_BE = robot_state_to_base(st)
    T_EC = _cam_geometry()
    img, depth, intr = _open_cam("wrist")
    if depth is None:
        return None, None, None
    u = int(round(float(u)))
    v = int(round(float(v)))
    r = 4
    patch = depth[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].astype(np.float64)
    valid = patch[patch > 0]
    if valid.size == 0:
        return None, None, T_BE
    d = float(np.median(valid))
    K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]])
    dist = np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3], dtype=float)
    p = pixel_to_base(float(u), float(v), d, K, T_BE, T_EC, dist=dist) * 1000.0
    p[2] += z_off_mm
    return p, d, T_BE


def cmd_locate(a) -> int:
    p, d, _T = _pixel_to_base_wrist(a.pixel[0], a.pixel[1], a.z_offset_mm)
    if p is None:
        out(ok=False, error="该像素无有效深度")
        return 1
    out(ok=True, base_xyz_mm=[round(float(x), 2) for x in p], depth_mm=round(d, 1))
    return 0


def _plan_from_base(p_base_mm, rpy, drop_mm, approach_mm, lift_mm):
    t_E = _tool_offset()
    R = rpy_zyx_to_matrix(*rpy)
    grasp = np.array(p_base_mm, dtype=float).copy()
    grasp[2] -= drop_mm
    flange = grasp - R @ t_E
    approach = flange.copy()
    approach[2] += approach_mm
    lift = flange.copy()
    lift[2] += lift_mm
    return dict(
        grasp_xyz_mm=[round(float(x), 2) for x in grasp],
        flange_xyz_mm=[round(float(x), 2) for x in flange],
        approach_xyz_mm=[round(float(x), 2) for x in approach],
        lift_xyz_mm=[round(float(x), 2) for x in lift],
        rpy=[round(float(x), 2) for x in rpy],
    )


def cmd_plan(a) -> int:
    p, d, _T = _pixel_to_base_wrist(a.pixel[0], a.pixel[1], a.z_offset_mm)
    if p is None:
        out(ok=False, error="该像素无有效深度")
        return 1
    plan = _plan_from_base(p, a.rpy, a.drop_mm, a.approach_mm, a.lift_mm)
    plan.update(ok=True, base_xyz_mm=[round(float(x), 2) for x in p], depth_mm=round(d, 1))
    out(**plan)
    return 0


def _commander():
    from robot import PiperCommander

    return PiperCommander(config=str(ROOT / "configs" / "robot_control.yaml"), can="can1")


_X, _Y, _Z, _RX, _RY, _RZ = 0, 0, 0, 0, 0, 0


def cmd_move(a) -> int:
    from robot import recover_joint_limits

    cmd = _commander()
    try:
        cmd.connect()
        cmd.reset_abort()
        cmd.enable()
        try:
            recover_joint_limits(cmd, speed=5)
        except Exception:  # noqa: BLE001
            pass
        cmd.hold(seconds=0.3, speed=a.speed)
        st = cmd.read_state()
        rpy = a.rpy if a.rpy else (st.rx_deg, st.ry_deg, st.rz_deg)
        cmd.move_pose_servo(float(a.x), float(a.y), float(a.z),
                            float(rpy[0]), float(rpy[1]), float(rpy[2]),
                            speed_percent=int(a.speed))
        time.sleep(0.3)
        st2 = cmd.read_state()
        out(ok=True, moved=True, **_state_json(st2))
    finally:
        try:
            pass  # 不调用 standby：电机保持使能，避免高位掉臂
        except Exception:  # noqa: BLE001
            pass
        cmd.close(standby=False)
    return 0


def cmd_jmove(a) -> int:
    """关节空间移动到目标关节角（避免笛卡尔路径撞限位）。"""
    from robot import recover_joint_limits

    cmd = _commander()
    try:
        cmd.connect()
        cmd.reset_abort()
        cmd.enable()
        try:
            recover_joint_limits(cmd, speed=5)
        except Exception:  # noqa: BLE001
            pass
        cmd.hold(seconds=0.3, speed=8)
        cmd.move_joints([float(v) for v in a.joints], speed=int(a.speed))
        time.sleep(0.3)
        st = cmd.read_state()
        out(ok=True, moved=True, **_state_json(st))
    finally:
        try:
            pass  # 不调用 standby：电机保持使能，避免高位掉臂
        except Exception:  # noqa: BLE001
            pass
        cmd.close(standby=False)
    return 0


def cmd_grip(a) -> int:
    cmd = _commander()
    try:
        cmd.connect()
        cmd.reset_abort()
        cmd.enable()
        st = cmd.read_state()
        if st.arm_status != 0:
            try:
                cmd.reset_abort()
            except Exception:  # noqa: BLE001
                pass
        target = 100.0 if a.cmd == "open" else 0.0
        err = None
        try:
            cmd.gripper(target, effort=int(a.effort))
        except Exception as exc:  # noqa: BLE001
            err = str(exc)[:100]
        time.sleep(0.5)
        st2 = cmd.read_state()
        out(ok=True, cmd=a.cmd, note=err, gripper_mm=round(st2.gripper_mm, 2))
    finally:
        try:
            pass  # 不调用 standby：电机保持使能，避免高位掉臂
        except Exception:  # noqa: BLE001
            pass
        cmd.close(standby=False)
    return 0


def cmd_park(a) -> int:
    from robot import recover_joint_limits

    cmd = _commander()
    try:
        cmd.connect()
        cmd.reset_abort()
        cmd.enable()
        try:
            recover_joint_limits(cmd, speed=5)
        except Exception:  # noqa: BLE001
            pass
        cmd.hold(seconds=0.3, speed=8)
        st = cmd.read_state()
        rpy = (st.rx_deg, st.ry_deg, st.rz_deg)
        # 分两步走，避免单步过大
        tx, ty, tz = float(a.x), float(a.y), float(a.z)
        for frac in (0.5, 1.0):
            px = st.x_mm + (tx - st.x_mm) * frac
            py = st.y_mm + (ty - st.y_mm) * frac
            pz = st.z_mm + (tz - st.z_mm) * frac
            cmd.reset_abort()
            cmd.move_pose_servo(px, py, pz, *rpy, speed_percent=8)
            time.sleep(0.3)
        st2 = cmd.read_state()
        out(ok=True, **_state_json(st2))
    finally:
        try:
            pass  # 不调用 standby：电机保持使能，避免高位掉臂
        except Exception:  # noqa: BLE001
            pass
        cmd.close(standby=False)
    return 0


def cmd_verify(a) -> int:
    import yaml

    ext = yaml.safe_load(open(ROOT / "results" / "extrinsic_third.yaml"))
    T_BC2 = np.asarray(ext["T_B_C2"], dtype=float)
    img, depth, intr = _open_cam("ext")
    if depth is None:
        out(ok=False, error="第三视角无深度")
        return 1
    u, v = int(round(a.pixel[0])), int(round(a.pixel[1]))
    patch = depth[max(0, v - 4):v + 5, max(0, u - 4):u + 5].astype(np.float64)
    valid = patch[patch > 0]
    if valid.size == 0:
        out(ok=False, error="该像素无有效深度")
        return 1
    d = float(np.median(valid))
    xsn = (u - intr.cx) / intr.fx
    ysn = (v - intr.cy) / intr.fy
    pC = np.array([xsn * d / 1000.0, ysn * d / 1000.0, d / 1000.0])
    pB = T_BC2[:3, :3] @ pC + T_BC2[:3, 3]
    out(ok=True, base_xyz_mm=[round(float(x), 2) for x in pB * 1000], depth_mm=round(d, 1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="机器人原子操作")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pose")
    p.set_defaults(func=cmd_pose)

    p = sub.add_parser("reset")
    p.set_defaults(func=cmd_reset)

    p = sub.add_parser("look")
    p.add_argument("--cam", choices=["wrist", "ext"], default="wrist")
    p.set_defaults(func=cmd_look)

    p = sub.add_parser("locate")
    p.add_argument("--pixel", nargs=2, type=float, required=True)
    p.add_argument("--z-offset-mm", type=float, default=0.0)
    p.set_defaults(func=cmd_locate)

    p = sub.add_parser("plan")
    p.add_argument("--pixel", nargs=2, type=float, required=True)
    p.add_argument("--z-offset-mm", type=float, default=0.0)
    p.add_argument("--drop-mm", type=float, default=20.0)
    p.add_argument("--approach-mm", type=float, default=100.0)
    p.add_argument("--lift-mm", type=float, default=120.0)
    p.add_argument("--rpy", nargs=3, type=float, default=[-149.3, -2.2, -93.3])
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("move")
    p.add_argument("--x", type=float, required=True)
    p.add_argument("--y", type=float, required=True)
    p.add_argument("--z", type=float, required=True)
    p.add_argument("--rpy", nargs=3, type=float, default=None)
    p.add_argument("--speed", type=int, default=8)
    p.set_defaults(func=cmd_move)

    p = sub.add_parser("jmove")
    p.add_argument("--joints", nargs=6, type=float, required=True)
    p.add_argument("--speed", type=int, default=8)
    p.set_defaults(func=cmd_jmove)

    p = sub.add_parser("grip")
    p.add_argument("--cmd", choices=["open", "close"], required=True)
    p.add_argument("--effort", type=int, default=400)
    p.set_defaults(func=cmd_grip)

    p = sub.add_parser("park")
    p.add_argument("--x", type=float, default=120.0)
    p.add_argument("--y", type=float, default=250.0)
    p.add_argument("--z", type=float, default=300.0)
    p.set_defaults(func=cmd_park)

    p = sub.add_parser("verify")
    p.add_argument("--pixel", nargs=2, type=float, required=True)
    p.set_defaults(func=cmd_verify)

    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
