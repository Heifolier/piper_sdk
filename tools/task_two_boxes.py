#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务：把两个药盒放进筐子（示教位置 + 安全层运动，全程不失能）。

先用 --dry-run 打印全部目标位姿，确认后再 --execute。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

sys.path.insert(0, "/home/wjh/handeye_calibration")

import numpy as np
import yaml

from robot import PiperCommander, recover_joint_limits  # noqa: E402

# 示教位置（基座系 mm）：顶面中心 xy、顶面 z、估计高度
BOXES = {
    "药盒A": {"xy": (499.3, 100.3), "top_z": 21.7, "height": 40.0},
    "药盒B": {"xy": (362.1, 62.8), "top_z": 37.0, "height": 40.0},
}
BASKET = {"xy": (466.6, -118.8), "rim_z": 65.5}
TABLE_Z = -1.5


def rpy_zyx_to_matrix(rx, ry, rz):
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)],
                   [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0],
                   [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--speed", type=int, default=8)
    ap.add_argument("--grasp-drop-mm", type=float, default=18.0, help="抓取点=顶面下方多少")
    ap.add_argument("--gripper-effort", type=int, default=400)
    ap.add_argument("--transfer-z", type=float, default=300.0)
    ap.add_argument("--drop-z", type=float, default=180.0, help="投放时夹爪中心高度")
    ap.add_argument("--only", default=None, help="只搬某个盒子（药盒A/药盒B）")
    a = ap.parse_args()

    tool = yaml.safe_load(open("/home/wjh/handeye_calibration/configs/tool_offset.yaml"))
    t_E = np.asarray(tool["tool_offset_end_mm"], dtype=float) / 1000.0
    grasp_rpy = tuple(float(v) for v in tool.get("grasp_rpy_deg", (-149.3, -2.2, -93.3)))
    R = rpy_zyx_to_matrix(*grasp_rpy)

    def flange_for(target_mm):
        p = np.asarray(target_mm, dtype=float) / 1000.0 - R @ t_E
        return tuple(round(float(v) * 1000.0, 1) for v in p)

    place_xy = BASKET["xy"]
    place_flange = flange_for((place_xy[0], place_xy[1], a.drop_z))
    plan = {}
    for name, b in BOXES.items():
        if a.only and a.only != name:
            continue
        top = b["top_z"]
        gx, gy = b["xy"]
        # 抓取点：顶面往下 grasp_drop（但不低于桌面 + 8mm）
        gz = max(TABLE_Z + 8.0, top - a.grasp_drop_mm)
        fl = flange_for((gx, gy, gz))
        approach = (fl[0], fl[1], a.transfer_z, *grasp_rpy)
        grasp = (*fl, *grasp_rpy)
        lift = (fl[0], fl[1], fl[2] + 130.0, *grasp_rpy)
        place_approach = (place_flange[0], place_flange[1], a.transfer_z, *grasp_rpy)
        place_drop = (*place_flange, *grasp_rpy)
        plan[name] = dict(top_z=top, grasp_pt=[gx, gy, round(gz, 1)],
                          approach=[round(v, 1) for v in approach],
                          grasp=[round(v, 1) for v in grasp],
                          lift=[round(v, 1) for v in lift],
                          place_approach=[round(v, 1) for v in place_approach],
                          place_drop=[round(v, 1) for v in place_drop])
    print(json.dumps({"boxes": list(plan), "plan": plan, "place_flange": place_flange},
                     ensure_ascii=False, indent=1))
    if not a.execute:
        print("[dry-run] 未运动")
        return 0

    cmd = PiperCommander(config="/home/wjh/handeye_calibration/configs/robot_control.yaml",
                         can="can1")
    done = []
    try:
        cmd.connect()
        cmd.reset_abort()
        cmd.enable()
        try:
            recover_joint_limits(cmd, speed=5)
        except Exception:
            pass
        cmd.hold(seconds=0.3, speed=8)
        for name, p in plan.items():
            print("=== %s ===" % name, flush=True)
            cmd.reset_abort()
            cmd.move_pose_servo(*p["approach"], speed_percent=a.speed)
            time.sleep(0.3)
            cmd.reset_abort()
            cmd.move_pose_servo(*p["grasp"], speed_percent=6)
            time.sleep(0.3)
            grip_note = None
            try:
                cmd.gripper(0.0, effort=a.gripper_effort)
            except Exception as exc:  # noqa: BLE001 - 夹到东西到不了0位属正常
                grip_note = str(exc)[:60]
            st = cmd.read_state()
            print("  合爪后开度: %.1f mm（%s）" % (st.gripper_mm or -1, grip_note or "到位"), flush=True)
            cmd.reset_abort()
            cmd.move_pose_servo(*p["lift"], speed_percent=a.speed)
            cmd.reset_abort()
            cmd.move_pose_servo(*p["place_approach"], speed_percent=a.speed)
            time.sleep(0.3)
            cmd.reset_abort()
            cmd.move_pose_servo(*p["place_drop"], speed_percent=6)
            time.sleep(0.3)
            cmd.gripper(100.0, effort=400)
            time.sleep(0.5)
            # 抬升离开
            fl = p["place_drop"]
            cmd.reset_abort()
            cmd.move_pose_servo(fl[0], fl[1], fl[2] + 130.0, fl[3], fl[4], fl[5],
                                speed_percent=a.speed)
            done.append(name)
            print("  %s 完成" % name, flush=True)
        # 回观察位
        cmd.reset_abort()
        cmd.move_pose_servo(350.0, 0.0, 430.0, *grasp_rpy, speed_percent=a.speed)
        print("全部完成:", done, flush=True)
    finally:
        try:
            cmd.close(standby=False)   # 保持使能
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
