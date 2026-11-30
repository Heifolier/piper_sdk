#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抖动诊断：单次位置伺服 vs 连续轨迹流 vs 分段，200Hz 反馈量化对比。

目的：定位"机械臂抖/一顿一顿"的真实来源，而不是凭感觉改参数。
对同一段直线位移（默认 60mm，+y 方向）分别用不同控制方式执行，
全程 200Hz 采样实际末端位姿，计算速度/加速度/速度纹波/方向反转/横向偏差，
并做残差频谱（看有没有固定频率的自激振荡）。

用法：
    python3 scripts/jitter_diag.py --distance-mm 60 --axis y --speed 10
输出：debug/jitter/report_<ts>.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import threading
import time
from datetime import datetime

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

AXIS_IDX = {"x": 0, "y": 1, "z": 2}


class Recorder:
    """200Hz 采样（arm.read_state() 读 SDK 缓存，开销小）。"""

    def __init__(self, arm, hz: float = 200.0) -> None:
        self.arm = arm
        self.period = 1.0 / hz
        self.t: list[float] = []
        self.ns: list[int] = []
        self.p: list[list[float]] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None
        self.overruns = 0

    def start(self) -> None:
        self._stop.clear(); self.t.clear(); self.ns.clear(); self.p.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self) -> None:
        nxt = time.perf_counter()
        while not self._stop.is_set():
            st = self.arm.read_state()
            if st is not None:
                self.t.append(time.monotonic())
                self.ns.append(int(st.host_ns))
                self.p.append([st.x_mm, st.y_mm, st.z_mm, st.rx_deg, st.ry_deg, st.rz_deg])
            nxt += self.period
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self.overruns += 1
                nxt = time.perf_counter()

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=1.0)
        return np.asarray(self.t), np.asarray(self.p), np.asarray(self.ns, dtype=np.int64)


def analyse(t: np.ndarray, p: np.ndarray, axis: int, ns: np.ndarray | None = None) -> dict:
    """从 200Hz 位姿序列算抖动相关指标。

    时基处理（关键）：用设备时间戳 ``host_ns`` 去重并计算 dt——SDK 缓存在轮询时
    可能返回同一帧，若用轮询时刻会让 dt 变小、速度虚高（实测能把 a_max 放大
    到几万 mm/s²，完全是伪差）。位置再做 3 点中值滤波压掉单点量化噪声。
    """
    if len(t) < 30:
        return {"error": f"too few samples ({len(t)})"}
    if ns is not None and len(ns) == len(t):
        keep = np.concatenate(([True], np.diff(ns) > 0))
        t, p, ns = t[keep], p[keep], ns[keep]
        if len(t) < 30:
            return {"error": f"too few unique samples ({len(t)})"}
        t = (ns - ns[0]).astype(np.float64) * 1e-9
        sample_hz = round(float(len(ns) / max(t[-1], 1e-6)), 1)
    else:
        sample_hz = None
    # 3 点中值滤波（位置）
    pm = p.copy()
    if len(p) >= 5:
        for k in range(1, len(p) - 1):
            pm[k] = np.median(p[k - 1:k + 2], axis=0)
    p = pm
    dt_all = np.diff(t)
    ok = dt_all > 1e-9
    if int(ok.sum()) < 20:
        return {"error": "bad timestamps"}
    t_i = t[:-1][ok]              # 每个区间的起始时刻
    p_i = p[:-1][ok]              # 对应位置
    dp = np.diff(p, axis=0)[ok]   # 区间位移
    dt = dt_all[ok]
    v = np.linalg.norm(dp[:, :3], axis=1) / dt
    a = np.diff(v) / np.maximum(dt[1:], 1e-9) if len(v) > 1 else np.zeros(0)

    thr = max(3.0, 0.08 * float(np.max(v)))
    idx = np.nonzero(v > thr)[0]
    if idx.size < 10:
        return {
            "samples": int(len(t)),
            "moving": False,
            "static_std_mm": round(float(np.std(p_i[:, :3], axis=0).mean()), 4),
            "static_p2p_mm": round(float(np.ptp(p_i[:, :3], axis=0).max()), 4),
            "static_std_deg": round(float(np.std(p_i[:, 3:], axis=0).mean()), 4),
            "v_max_mm_s": round(float(np.max(v)), 2),
            "sample_hz": sample_hz,
        }
    i0, i1 = int(idx[0]), int(idx[-1]) + 1
    tw = t_i[i0:i1]
    vw = v[i0:i1]
    aw = a[max(0, i0 - 1):min(len(a), i1)]

    k = 5
    if len(vw) > 2 * k:
        v_smooth = np.convolve(vw, np.ones(k) / k, mode="same")
        ripple = vw - v_smooth
        cruise = slice(k, len(vw) - k)
        ripple_rms = float(np.sqrt(np.mean(ripple[cruise] ** 2)))
        v_mean = float(np.mean(vw[cruise]))
    else:
        ripple_rms, v_mean = 0.0, float(np.mean(vw))

    along = p_i[i0:i1, axis]
    ts = tw - tw[0]
    if len(ts) > 4:
        coef = np.polyfit(ts, along, 1)
        resid = along - np.polyval(coef, ts)
        resid_rms = float(np.sqrt(np.mean(resid ** 2)))
        n = len(resid)
        spec = np.abs(np.fft.rfft(resid * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, d=float(np.mean(np.diff(ts))))
        if len(spec) > 2:
            pk = int(np.argmax(spec[1:]) + 1)
            dom_f = float(freqs[pk])
            dom_amp = float(2.0 * spec[pk] / max(1, n))
        else:
            dom_f, dom_amp = 0.0, 0.0
    else:
        resid_rms, dom_f, dom_amp = 0.0, 0.0, 0.0

    v_along = np.diff(along) / np.diff(tw)
    sign = np.sign(np.where(np.abs(v_along) > 1.0, v_along, 0))
    sign_nz = sign[sign != 0]
    reversals = int(np.sum(np.diff(sign_nz) != 0)) if len(sign_nz) > 1 else 0

    # ---- 高频抖动（>5Hz）：去掉 <5Hz 慢变（加减速/走势）后的残差 ----
    # 用 100ms 滑动平均作为低频基线（fs=200Hz -> 20 点），残差即高频抖动
    win = 20
    hf_pos = 0.0
    hf_deg = 0.0
    band_f = 0.0
    band_amp = 0.0
    if len(p_i) > win * 3:
        seg = p_i[i0:i1]
        if len(seg) > win * 2:
            kern = np.ones(win) / win
            for col in range(3):
                slow = np.convolve(seg[:, col], kern, mode="same")
                hf = (seg[:, col] - slow)[win:-win]
                hf_pos = max(hf_pos, float(np.sqrt(np.mean(hf ** 2))))
            for col in range(3, 6):
                slow = np.convolve(seg[:, col], kern, mode="same")
                hf = (seg[:, col] - slow)[win:-win]
                hf_deg = max(hf_deg, float(np.sqrt(np.mean(hf ** 2))))
            # 频带峰值（5~50Hz）
            n = len(seg) - 2 * win
            if n > 16:
                col = axis
                slow = np.convolve(seg[:, col], kern, mode="same")
                hf = (seg[:, col] - slow)[win:-win]
                fs = 200.0
                spec = np.abs(np.fft.rfft(hf * np.hanning(len(hf))))
                fr = np.fft.rfftfreq(len(hf), d=1.0 / fs)
                m = (fr >= 5.0) & (fr <= 50.0)
                if m.any():
                    k2 = int(np.argmax(spec[m]))
                    band_f = float(fr[m][k2])
                    band_amp = float(2.0 * spec[m][k2] / max(1, len(hf)))

    perp_idx = [i for i in (0, 1, 2) if i != axis]
    perp = p_i[i0:i1][:, perp_idx] - p_i[i0, perp_idx]
    lateral_rms = float(np.sqrt(np.mean(np.sum(perp ** 2, axis=1))))
    lateral_max = float(np.max(np.linalg.norm(perp, axis=1)))

    return {
        "samples": int(len(t)),
        "moving": True,
        "sample_hz": sample_hz,
        "duration_s": round(float(tw[-1] - tw[0]), 3),
        "dist_mm": round(float(abs(along[-1] - along[0])), 2),
        "v_mean_mm_s": round(v_mean, 1),
        "v_max_mm_s": round(float(np.max(vw)), 1),
        "v_ripple_rms_mm_s": round(ripple_rms, 2),
        "v_ripple_ratio": round(ripple_rms / max(v_mean, 1e-6), 3),
        "pos_resid_rms_mm": round(resid_rms, 3),
        "osc_dom_freq_hz": round(dom_f, 2),
        "osc_dom_amp_mm": round(dom_amp, 3),
        "a_max_mm_s2": round(float(np.max(np.abs(aw))) if len(aw) else 0.0, 1),
        "a_rms_mm_s2": round(float(np.sqrt(np.mean(aw ** 2))) if len(aw) else 0.0, 1),
        "reversals": reversals,
        "lateral_rms_mm": round(lateral_rms, 3),
        "lateral_max_mm": round(lateral_max, 3),
        "hf_jitter_pos_mm": round(hf_pos, 4),
        "hf_jitter_rot_deg": round(hf_deg, 4),
        "hf_band_peak_hz": round(band_f, 2),
        "hf_band_amp_mm": round(band_amp, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance-mm", type=float, default=60.0)
    ap.add_argument("--axis", choices=["x", "y", "z"], default="y")
    ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--out", default="debug/jitter")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from robot import PiperCommander, recover_joint_limits

    with open("configs/robot_control.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    # 诊断实验：临时放开单步限制（仅本进程内），以便测试"单次位置伺服"大步长；
    # 工作空间盒 / 关节限位 / 速度 / 状态检查全部保留。
    cfg_large = json.loads(json.dumps(cfg))
    cfg_large["limits"]["max_step_mm"] = 90.0   # 安全层硬上限 100mm
    cfg_large["limits"]["max_step_deg"] = 20.0  # 安全层硬上限 30°

    axis = AXIS_IDX[args.axis]
    report: dict = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "axis": args.axis, "distance_mm": args.distance_mm,
                    "speed_percent": args.speed, "runs": {}}

    with PiperCommander(config=cfg, can="can0") as base_arm:
        base_arm.connect()
        base_arm.reset_abort()
        base_arm.enable()
        try:
            recover_joint_limits(base_arm, speed=5)
        except Exception:  # noqa: BLE001
            pass
        base_arm.hold(seconds=0.6, speed=args.speed)
        start = np.array(base_arm.read_state().pose())
        delta = np.zeros(3)
        delta[axis] = args.distance_mm
        target = start.copy()
        target[:3] += delta
        print(f"[diag] 起点 {np.round(start[:3],1)} → 目标 {np.round(target[:3],1)} "
              f"({args.axis} {args.distance_mm:+.0f}mm, speed {args.speed}%)", flush=True)

        # 用大步长配置的独立 commander（复用同一 CAN 连接不方便，这里每次测试重建）
        # 简化：诊断统一用 cfg_large 的 commander，分段测试手动控制步长
    base_arm.close(standby=True)

    def run_case(name: str, fn) -> None:
        """fn(arm) 执行一次前进+返回；返回前关闭 commander。"""
        with PiperCommander(config=cfg_large, can="can0") as arm:
            arm.connect(); arm.reset_abort(); arm.enable()
            arm.hold(seconds=0.5, speed=args.speed)
            # 回到起点（单次位置伺服）
            cur = np.array(arm.read_state().pose())
            if np.linalg.norm((start - cur)[:3]) > 2.0:
                arm.move_pose(*start, speed_percent=args.speed)
            rec = Recorder(arm)
            rec.start()
            t0 = time.monotonic()
            try:
                fn(arm)
            finally:
                elapsed = time.monotonic() - t0
                t, p, ns = rec.stop()
            m = analyse(t, p, axis, ns)
            m["wall_s"] = round(elapsed, 3)
            m["rec_overruns"] = rec.overruns
            report["runs"][name] = m
            print(f"[diag] {name}: {json.dumps(m, ensure_ascii=False)[:300]}", flush=True)
            # 回起点
            try:
                arm.move_pose(*start, speed_percent=args.speed)
            except Exception as exc:  # noqa: BLE001
                print(f"[diag] 回位警告: {str(exc)[:80]}", flush=True)
            arm.standby()
        time.sleep(0.8)

    def servo_single(arm):
        arm.move_pose(*target, speed_percent=args.speed)

    def servo_step(mm: float):
        def fn(arm):
            cur = np.array(arm.read_state().pose())
            n = int(math.ceil(args.distance_mm / mm))
            for i in range(1, n + 1):
                p = cur.copy(); p[axis] += args.distance_mm * i / n
                arm.move_pose(*p, speed_percent=args.speed)
        return fn

    def stream_quintic(rate_hz: float, speed_pct: int):
        """连续轨迹流：每 1/rate 发一个随时间变化的目标（当前 smooth 模式的做法）。"""
        def fn(arm):
            from robot.profile import plan_duration, quintic, interpolate
            from robot.ik import pose_delta
            cur = np.array(arm.read_state().pose())
            dur = plan_duration(cur, target, max_speed_mm_s=90.0, min_duration_s=0.4)
            spd = arm.safety.check_speed(speed_pct)
            arm.set_mode(0x00, spd)
            t0 = time.monotonic(); last_hb = -1e9; interval = 1.0 / rate_hz
            nxt = time.perf_counter()
            while True:
                now = time.monotonic(); t = now - t0
                if t > dur + 0.25:
                    # 收尾：继续发终点目标直到到位（与位置伺服同样的到位判据）
                    nxt += interval
                    d = nxt - time.perf_counter()
                    if d > 0:
                        time.sleep(d)
                    else:
                        nxt = time.perf_counter()
                    if now - last_hb > 0.1:
                        arm._send_motionctrl(0x01, 0x00, spd); last_hb = now
                    arm._send_endpose(target)
                    st_now = arm.read_state()
                    dp, _ = pose_delta(st_now.pose(), target)
                    if dp <= 2.0 or t > dur + 4.0:
                        break
                    continue
                s = quintic(t / dur) if t < dur else 1.0
                p = interpolate(cur, target, s)
                if now - last_hb > 0.1:
                    arm._send_motionctrl(0x01, 0x00, spd); last_hb = now
                arm._send_endpose(p)
                nxt += interval
                d = nxt - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                else:
                    nxt = time.perf_counter()
        return fn

    # ---- 实验 ----
    run_case("static_hold", lambda arm: arm.hold(seconds=3.0, speed=args.speed))
    for spd in (5, 10, 20, 30):
        run_case(f"servo_sps{spd}", lambda arm, s=spd: arm.move_pose(*target, speed_percent=s))
    run_case("stream100_sps10", stream_quintic(100.0, 10))
    run_case("stream100_sps20", stream_quintic(100.0, 20))
    run_case("segmented_25mm_sps10", servo_step(25.0))
    run_case("segmented_25mm_sps20", lambda arm: (arm.move_pose(*target, speed_percent=20)))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(args.out, f"report_{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"\n[diag] 报告: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
