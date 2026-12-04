#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""录制 + 执行：两个药盒 → 筐子，同时录第三视角和腕部相机视频。

用法（位置由外部测量后传入）：
  python3 tools/record_task.py \
      --box1-x 354 --box1-y 150 --box2-x 468 --box2-y 96 \
      --drop-x 435 --drop-y -156 --out-dir debug/record_20261204
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/home/wjh/handeye_calibration")

import numpy as np
import cv2
import yaml

from drivers.orbbec_camera import OrbbecCamera  # noqa: E402
from robot import PiperCommander, recover_joint_limits  # noqa: E402

RPY = (-149.3, -2.2, -93.3)
FPS = 15


def rpy_zyx_to_matrix(rx, ry, rz):
    rx, ry, rz = [math.radians(v) for v in (rx, ry, rz)]
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class CamRecorder(threading.Thread):
    """后台线程：持续抓帧并写 MP4。"""

    def __init__(self, serial: str, path: Path, label: str, size=(640, 480)):
        super().__init__(daemon=True)
        self.serial = serial
        self.path = path
        self.label = label
        self.stop_flag = threading.Event()
        self.frames = 0
        self.error: str | None = None

    def run(self) -> None:
        try:
            cam = OrbbecCamera(width=640, height=480, fps=30, serial=self.serial)
            cam.start()
            writer = None
            try:
                t_last = 0.0
                while not self.stop_flag.is_set():
                    f = cam.read(timeout=1.0)
                    if f is None:
                        continue
                    now = time.monotonic()
                    if now - t_last < 1.0 / FPS:
                        continue
                    t_last = now
                    bgr = f.bgr.copy()
                    cv2.putText(bgr, f"{self.label} {time.strftime('%H:%M:%S')}",
                                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if writer is None:
                        h, w = bgr.shape[:2]
                        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 FPS, (w, h))
                    writer.write(bgr)
                    self.frames += 1
            finally:
                if writer is not None:
                    writer.release()
                cam.stop()
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"

    def stop(self) -> None:
        self.stop_flag.set()
        self.join(timeout=6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--box1-x", type=float, required=True)
    ap.add_argument("--box1-y", type=float, required=True)
    ap.add_argument("--box2-x", type=float, required=True)
    ap.add_argument("--box2-y", type=float, required=True)
    ap.add_argument("--drop-x", type=float, required=True)
    ap.add_argument("--drop-y", type=float, required=True)
    ap.add_argument("--out-dir", default="/home/wjh/handeye_calibration/debug/record")
    ap.add_argument("--grasp-z", type=float, default=6.0)
    ap.add_argument("--speed", type=int, default=8)
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tool = yaml.safe_load(open("/home/wjh/handeye_calibration/configs/tool_offset.yaml"))
    t_E = np.asarray(tool["tool_offset_end_mm"], dtype=float) / 1000.0
    R = rpy_zyx_to_matrix(*RPY)

    def flange(x, y, z):
        p = np.array([x, y, z]) / 1000.0 - R @ t_E
        return tuple(round(float(v) * 1000.0, 1) for v in p)

    boxes = [("药盒1", flange(a.box1_x, a.box1_y, a.grasp_z)),
             ("药盒2", flange(a.box2_x, a.box2_y, a.grasp_z))]
    drop = flange(a.drop_x, a.drop_y, 180.0)
    plan = {"boxes": str(boxes), "drop": drop}
    print("计划:", json.dumps(plan, ensure_ascii=False), flush=True)

    # 启动两路录像
    rec_w = CamRecorder("CC1Z862006E", out / "wrist.mp4", "WRIST")
    rec_e = CamRecorder("CC1V862001H", out / "ext.mp4", "EXT")
    rec_w.start()
    rec_e.start()
    time.sleep(1.0)

    cmd = PiperCommander(config="/home/wjh/handeye_calibration/configs/robot_control.yaml",
                         can="can1")
    t0 = time.time()
    try:
        cmd.connect()
        cmd.reset_abort()
        cmd.enable()
        try:
            recover_joint_limits(cmd, speed=5)
        except Exception:
            pass
        cmd.hold(seconds=0.3, speed=8)
        cmd.gripper(100.0, effort=400)
        cmd.reset_abort()
        cmd.move_pose_servo(350.0, 0.0, 430.0, *RPY, speed_percent=a.speed)
        for name, fl in boxes:
            print(f"=== {name} ===", flush=True)
            cmd.reset_abort()
            cmd.move_pose_servo(fl[0], fl[1], 300.0, *RPY, speed_percent=10)
            cmd.reset_abort()
            cmd.move_pose_servo(*fl, *RPY, speed_percent=6)
            time.sleep(0.3)
            st = cmd.read_state()
            print("  到位 z=%.1f 开度=%.1f" % (st.z_mm, st.gripper_mm), flush=True)
            try:
                cmd.gripper(0.0, effort=400)
            except Exception:
                print("  合爪超时(可能夹住)", flush=True)
            time.sleep(0.4)
            st = cmd.read_state()
            print("  合爪后开度=%.1f" % st.gripper_mm, flush=True)
            cmd.reset_abort()
            cmd.move_pose_servo(fl[0], fl[1], 260.0, *RPY, speed_percent=8)
            cmd.reset_abort()
            cmd.move_pose_servo(drop[0], drop[1], 300.0, *RPY, speed_percent=10)
            cmd.reset_abort()
            cmd.move_pose_servo(*drop, *RPY, speed_percent=6)
            time.sleep(0.3)
            cmd.gripper(100.0, effort=400)
            time.sleep(0.6)
            print("  已释放", flush=True)
            cmd.reset_abort()
            cmd.move_pose_servo(350.0, 0.0, 430.0, *RPY, speed_percent=8)
        # 结束：回到筐上方俯视验证
        cmd.reset_abort()
        cmd.move_pose_servo(drop[0], drop[1], 400.0, *RPY, speed_percent=8)
        time.sleep(2.0)   # 多录 2 秒验证画面
        print("任务完成，用时 %.1fs" % (time.time() - t0), flush=True)
    finally:
        try:
            cmd.close(standby=False)
        except Exception:
            pass
        rec_w.stop()
        rec_e.stop()

    print(json.dumps({
        "ok": True, "wrist_frames": rec_w.frames, "ext_frames": rec_e.frames,
        "wrist_err": rec_w.error, "ext_err": rec_e.error,
        "wrist_mp4": str(out / "wrist.mp4"), "ext_mp4": str(out / "ext.mp4"),
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
