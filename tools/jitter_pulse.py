#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运动脉动（粘滑）量化：不同速度 / 不同控制方式下的速度剖面分析。

判据：
- 对 200Hz 反馈做 8Hz 低通（去掉 34Hz 反馈假象），得到"可见速度剖面"；
- 统计脉动次数（速度低于均值 50% 的连续段）、速度变异系数 CV、最深跌幅、
  脉动主频。脉动越少越快 → 运动越平顺。

用法：
    python3 scripts/jitter_pulse.py --distance-mm 60
输出：debug/jitter/pulse_<ts>.json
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
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LP_CUT_HZ = 8.0


def lowpass(x: np.ndarray, fs: float, cut: float = LP_CUT_HZ) -> np.ndarray:
    """一阶 IIR 低通（够用且无相位失真顾虑：只用于包络统计）。"""
    if len(x) == 0:
        return x
    alpha = math.exp(-2.0 * math.pi * cut / fs)
    y = np.empty_like(x, dtype=float)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * y[i - 1] + (1 - alpha) * x[i]
    return y


class Rec:
    def __init__(self, arm, hz: float = 200.0) -> None:
        self.arm = arm; self.period = 1 / hz
        self.ns: list[int] = []; self.p: list[list[float]] = []
        self._stop = threading.Event(); self._th = None

    def start(self):
        self._stop.clear(); self.ns.clear(); self.p.clear()
        self._th = threading.Thread(target=self._loop, daemon=True); self._th.start()

    def _loop(self):
        nxt = time.perf_counter()
        while not self._stop.is_set():
            st = self.arm.read_state()
            if st is not None:
                self.ns.append(int(st.host_ns)); self.p.append(list(st.pose()))
            nxt += self.period
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.perf_counter()

    def stop(self):
        self._stop.set(); self._th and self._th.join(timeout=1.0)
        return np.asarray(self.ns, dtype=np.int64), np.asarray(self.p)


def pulse_metrics(ns: np.ndarray, p: np.ndarray, axis: int) -> dict:
    """只看**巡航段内部**是否停顿/脉动（起停段天然会减速，不能算抖）。"""
    if len(ns) < 50:
        return {"error": "few samples"}
    keep = np.concatenate(([True], np.diff(ns) > 0))
    ns, p = ns[keep], p[keep]
    t = (ns - ns[0]).astype(float) * 1e-9
    dt = np.diff(t)
    ok = dt > 1e-9
    dp = np.diff(p, axis=0)[ok]
    dt = dt[ok]
    t_i = t[:-1][ok]
    pos = p[:-1][ok][:, axis]
    v = np.abs(dp[:, axis]) / dt
    fs = 1.0 / float(np.median(dt))
    v_lp = lowpass(v, fs)
    thr = max(2.0, 0.05 * float(v_lp.max()))
    idx = np.nonzero(v_lp > thr)[0]
    if idx.size < 20:
        return {"error": "no motion window"}
    i0, i1 = int(idx[0]), int(idx[-1])
    traveled = pos[i1] - pos[i0]
    if abs(traveled) < 1e-6:
        return {"error": "no displacement"}
    frac = (pos[i0:i1 + 1] - pos[i0]) / traveled
    # 巡航段：行程 20%~80%（避开加减速）
    cruise = np.nonzero((frac >= 0.2) & (frac <= 0.8))[0] + i0
    if cruise.size < 10:
        return {"error": "no cruise window"}
    seg = v_lp[cruise[0]:cruise[-1] + 1]
    mean = float(np.mean(seg))
    if mean < 1e-6:
        return {"error": "zero cruise speed"}
    low = seg < 0.7 * mean
    # 统计连续低段（>=30ms 才算一次真停顿）
    min_len = max(2, int(0.03 * fs))
    dips = 0
    i = 0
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
    dur = float(t_i[cruise[-1]] - t_i[cruise[0]])
    return {
        "cruise_duration_s": round(dur, 3),
        "cruise_v_mean": round(mean, 1),
        "cruise_cv": round(float(np.std(seg) / mean), 3),
        "cruise_min_ratio": round(float(np.min(seg) / mean), 3),
        "cruise_max_ratio": round(float(np.max(seg) / mean), 3),
        "interior_stalls": dips,
        "stall_time_ratio": round(float(np.sum(low) / len(low)), 3),
        "total_duration_s": round(float(t_i[i1] - t_i[i0]), 3),
        "travel_mm": round(float(abs(traveled)), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance-mm", type=float, default=60.0)
    ap.add_argument("--axis", choices=["x", "y", "z"], default="y")
    ap.add_argument("--out", default="debug/jitter")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    axis = {"x": 0, "y": 1, "z": 2}[args.axis]

    from robot import PiperCommander, recover_joint_limits
    from robot.profile import plan_duration, quintic, interpolate
    from robot.ik import pose_delta

    with open("configs/robot_control.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg_big = json.loads(json.dumps(cfg))
    cfg_big["limits"]["max_step_mm"] = 90.0
    cfg_big["limits"]["max_step_deg"] = 20.0

    report = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "distance_mm": args.distance_mm, "axis": args.axis, "runs": {}}

    def one(mode: str, speed: int, base: np.ndarray, target: np.ndarray) -> None:
        with PiperCommander(config=cfg_big, can="can0") as arm:
            arm.connect(); arm.reset_abort(); arm.enable()
            try:
                recover_joint_limits(arm, speed=5)
            except Exception:  # noqa: BLE001
                pass
            arm.hold(seconds=0.4, speed=speed)
            # 回起点
            cur = np.array(arm.read_state().pose())
            if np.linalg.norm((base - cur)[:3]) > 2.0:
                arm.move_pose(*base, speed_percent=speed)
            rec = Rec(arm); rec.start()
            try:
                if mode == "servo":
                    arm.move_pose(*target, speed_percent=speed)
                else:
                    cur = np.array(arm.read_state().pose())
                    dur = plan_duration(cur, target, max_speed_mm_s=300.0, min_duration_s=0.3)
                    spd = arm.safety.check_speed(speed)
                    arm.set_mode(0x00, spd)
                    t0 = time.monotonic(); last_hb = -1e9; nxt = time.perf_counter()
                    while True:
                        now = time.monotonic(); t = now - t0
                        if now - last_hb > 0.1:
                            arm._send_motionctrl(0x01, 0x00, spd); last_hb = now
                        if t >= dur:
                            arm._send_endpose(target)
                            if pose_delta(arm.read_state().pose(), target)[0] <= 2.0 or t > dur + 5:
                                break
                        else:
                            arm._send_endpose(interpolate(cur, target, quintic(t / dur)))
                        nxt += 0.01
                        d = nxt - time.perf_counter()
                        if d > 0:
                            time.sleep(d)
                        else:
                            nxt = time.perf_counter()
            finally:
                time.sleep(0.1)
                ns, p = rec.stop()
            m = pulse_metrics(ns, p, axis)
            m["mode"] = mode; m["speed"] = speed
            key = f"{mode}_sps{speed}"
            report["runs"][key] = m
            print(f"[pulse] {key:18s} {json.dumps({k: v for k, v in m.items() if k not in ('samples',)}, ensure_ascii=False)}", flush=True)
            try:
                arm.move_pose(*base, speed_percent=speed)
            except Exception:  # noqa: BLE001
                pass
            arm.standby()
        time.sleep(0.7)

    # 取一次基准位姿
    with PiperCommander(config=cfg_big, can="can0") as a0:
        a0.connect(); a0.reset_abort(); a0.enable(); a0.hold(seconds=0.4, speed=10)
        base = np.array(a0.read_state().pose())
        a0.standby()
    target = base.copy(); target[:3][axis] += args.distance_mm

    for speed in (5, 10, 20, 30):
        one("servo", speed, base, target)
    for speed in (10, 20, 30):
        one("stream", speed, base, target)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(args.out, f"pulse_{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"\n[pulse] 报告: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
