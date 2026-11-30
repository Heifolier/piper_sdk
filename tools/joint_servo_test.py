#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""关节空间位置伺服平滑性验证（对比"小步+等停稳"）。

做同一段大角度回转（默认 j1 +20°、j4 -15°、j6 +10°）：
  A) steps 模式：每步 ≤4°，每步等停稳（旧归位方式）
  B) servo 模式：一次 move_joints_servo 下发（新方式）
各 200Hz 采样关节角 + 相机录像，统计每关节速度剖面里的"内部停顿"次数。

用法：python3 scripts/joint_servo_test.py [--skip-steps]
输出：debug/joint_servo/report_<ts>.json + 两段 mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def lowpass(x, fs, cut=8.0):
    if len(x) == 0:
        return x
    a = math.exp(-2.0 * math.pi * cut / fs)
    y = np.empty_like(x, dtype=float)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = a * y[i - 1] + (1 - a) * x[i]
    return y


def joint_pulse(ts, J):
    """每关节速度剖面的内部停顿统计。

    只统计**行程中段**（20%~80%）：起步加速、末端减速天然会慢，不能算"停顿"。
    """
    if len(ts) < 50:
        return {"error": "few samples"}
    dt_all = np.diff(ts)
    ok = dt_all > 1e-9
    t = ts[:-1][ok]
    J0 = J[:-1][ok]
    J1 = J[1:][ok]
    dt = dt_all[ok]
    V = np.abs(J1 - J0) / dt[:, None]
    fs = 1.0 / float(np.median(dt))
    out = {}
    for k in range(6):
        v = lowpass(V[:, k], fs)
        thr = max(0.05, 0.03 * float(v.max()))
        idx = np.nonzero(v > thr)[0]
        if idx.size < 20:
            out[f"j{k+1}"] = {"moving": False}
            continue
        i0, i1 = int(idx[0]), int(idx[-1])
        # 行程 20%~80% 的子段
        pos = J1[:, k]
        traveled = pos[i1] - pos[i0]
        if abs(traveled) < 1e-6:
            out[f"j{k+1}"] = {"moving": False}
            continue
        frac = (pos[i0:i1 + 1] - pos[i0]) / traveled
        cr = np.nonzero((frac >= 0.2) & (frac <= 0.8))[0] + i0
        if cr.size < 8:
            out[f"j{k+1}"] = {"moving": False}
            continue
        seg = v[cr[0]:cr[-1] + 1]
        mean = float(np.mean(seg))
        if mean <= 0:
            out[f"j{k+1}"] = {"moving": False}
            continue
        low = seg < 0.5 * mean
        min_len = max(2, int(0.03 * fs))
        dips, i = 0, 0
        while i < len(low):
            if low[i]:
                j = i
                while j < len(low) and low[j]:
                    j += 1
                if j - i >= min_len:
                    dips += 1
                i = j
            else:
                i += 1
        out[f"j{k+1}"] = {
            "moving": True,
            "duration_s": round(float(t[i1] - t[i0]), 3),
            "v_cruise_mean_deg_s": round(mean, 1),
            "cruise_cv": round(float(np.std(seg) / mean), 3),
            "cruise_min_ratio": round(float(np.min(seg) / mean), 3),
            "interior_stalls": dips,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-steps", action="store_true")
    ap.add_argument("--out", default="debug/joint_servo")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from robot import PiperCommander, recover_joint_limits
    from robot.ik import numeric_ik
    from drivers.depth_camera import DepthCamera
    import cv2

    report = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "runs": {}}

    def measure(name: str, fn, cam) -> None:
        rows = []
        stop = threading.Event()
        frames = []

        def rec():
            nxt = time.perf_counter()
            while not stop.is_set():
                st = arm.read_state()
                if st is not None:
                    rows.append((st.host_ns * 1e-9, list(st.joints_deg)))
                nxt += 0.005
                d = nxt - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                else:
                    nxt = time.perf_counter()

        def grab():
            writer = cv2.VideoWriter(os.path.join(args.out, f"{name}.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (640, 480))
            while not stop.is_set():
                fr = cam.read(timeout=1.0)
                if fr is not None:
                    writer.write(fr[0])
            writer.release()

        rt = threading.Thread(target=rec, daemon=True)
        gt = threading.Thread(target=grab, daemon=True)
        rt.start(); gt.start()
        t0 = time.monotonic()
        try:
            fn()
        finally:
            elapsed = time.monotonic() - t0
            stop.set(); rt.join(timeout=1.0); gt.join(timeout=2.0)
        ns = np.array([r[0] for r in rows])
        J = np.array([r[1] for r in rows])
        keep = np.concatenate(([True], np.diff(ns) > 0))
        ns, J = ns[keep], J[keep]
        ts = ns - ns[0]
        res = joint_pulse(ts, J)
        report["runs"][name] = {"wall_s": round(elapsed, 2), "joints": res}
        tot = sum(v.get("interior_stalls", 0) for v in res.values())
        print(f"[joint] {name}: wall={elapsed:.2f}s 各关节内部停顿总数={tot}")
        for k, v in res.items():
            if v.get("moving"):
                print(f"    {k}: {v['duration_s']}s v={v['v_cruise_mean_deg_s']}°/s "
                      f"cv={v['cruise_cv']} 最小/均值={v['cruise_min_ratio']} "
                      f"停顿={v['interior_stalls']}")

    with PiperCommander(config="configs/robot_control.yaml", can="can0") as arm:
        arm.connect(); arm.reset_abort(); arm.enable()
        try:
            recover_joint_limits(arm, speed=5)
        except Exception:  # noqa: BLE001
            pass
        arm.hold(seconds=0.5, speed=20)
        cam = DepthCamera(640, 480, 30); cam.start()
        try:
            st = arm.read_state()
            base = list(st.joints_deg)
            # 目标：j1 +20°, j4 -15°, j6 +10°（IK 可达性粗略校验交给 move_joints_servo）
            tgt = list(base)
            tgt[0] += 20.0
            tgt[3] -= 15.0
            tgt[5] += 10.0
            print(f"[joint] 起始关节 {[round(v,1) for v in base]}")
            print(f"[joint] 目标关节 {[round(v,1) for v in tgt]}")

            if not args.skip_steps:
                def steps_move():
                    n = max(1, int(math.ceil(max(abs(t - c) for t, c in zip(tgt, base)) / 4.0)))
                    for i in range(1, n + 1):
                        j = [base[k] + (tgt[k] - base[k]) * i / n for k in range(6)]
                        arm.move_joints(j, speed=20)
                measure("A_steps", steps_move, cam)
                # 回起点（sero 一次）
                cur = list(arm.read_state().joints_deg)
                arm.move_joints_servo(base, speed_percent=20)
                time.sleep(0.8)

            def servo_move():
                arm.move_joints_servo(tgt, speed_percent=20)
            measure("B_servo", servo_move, cam)
            time.sleep(0.8)
            arm.move_joints_servo(base, speed_percent=20)
        finally:
            cam.stop()
            arm.standby()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(args.out, f"report_{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"\n[joint] 报告: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
