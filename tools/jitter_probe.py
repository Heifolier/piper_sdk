#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抖动真伪判定：反馈位姿 vs 关节角正解 vs 相机画面，三通道互证。

背景：诊断发现所有运动工况的抖动主频都精确在 33.3 Hz（= 200Hz/6），与速度、
控制方式无关。怀疑是「6 关节反馈分帧到达 → 末端位姿由混合帧合成」造成的重建
假象。本脚本同时采集：

1. ``end_pose``（固件给的末端位姿）
2. ``fk(joints)``（用 6 关节角在本机做正解，关节角同帧采集）
3. 腕部相机画面（12.5fps，相位相关算帧间位移）

若 33.3Hz 只在 (1) 出现、在 (2)(3) 不出现 → 假象，真实运动是平滑的；
若 (2)(3) 也有 → 真实机械振动，需要从速度/结构找原因。

用法：
    python3 scripts/jitter_probe.py --distance-mm 60 --speed 10
输出：debug/jitter/probe_<ts>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CAM_HZ = 12.5


class Probe:
    """200Hz 记录 end_pose + joints，同时抓相机帧。"""

    def __init__(self, arm, cam) -> None:
        self.arm = arm
        self.cam = cam
        self.frames: list[np.ndarray] = []
        self._stop = threading.Event()
        self._t: list[float] = []
        self._ns: list[int] = []
        self._pose: list[list[float]] = []
        self._joints: list[list[float]] = []
        self._th: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear(); self.frames.clear()
        self._t.clear(); self._ns.clear(); self._pose.clear(); self._joints.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self) -> None:
        nxt = time.perf_counter()
        while not self._stop.is_set():
            st = self.arm.read_state()
            if st is not None:
                self._t.append(time.monotonic())
                self._ns.append(int(st.host_ns))
                self._pose.append(list(st.pose()))
                self._joints.append(list(st.joints_deg))
            nxt += 0.005
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.perf_counter()

    def grab_frames(self, n: int = 60) -> None:
        for _ in range(n):
            fr = self.cam.read(timeout=1.0)
            if fr is not None:
                self.frames.append(fr[0].copy())
            if self._stop.is_set():
                break

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=1.0)
        return (np.asarray(self._t), np.asarray(self._pose),
                np.asarray(self._joints), np.asarray(self._ns, dtype=np.int64))


def hf_metric(arr: np.ndarray, win: int = 20) -> tuple[float, float, float]:
    """返回 (HF RMS 各列最大, 33.3Hz 幅值, 频带峰值 Hz)。arr: (n, k)"""
    if len(arr) < win * 3:
        return 0.0, 0.0, 0.0
    kern = np.ones(win) / win
    best_rms = 0.0
    best_amp = 0.0
    best_f = 0.0
    fs = 200.0
    for col in range(arr.shape[1]):
        slow = np.convolve(arr[:, col], kern, mode="same")
        hf = (arr[:, col] - slow)[win:-win]
        rms = float(np.sqrt(np.mean(hf ** 2)))
        best_rms = max(best_rms, rms)
        spec = np.abs(np.fft.rfft(hf * np.hanning(len(hf))))
        fr = np.fft.rfftfreq(len(hf), d=1.0 / fs)
        m = (fr >= 5.0) & (fr <= 60.0)
        if m.any():
            k = int(np.argmax(spec[m]))
            amp = float(2.0 * spec[m][k] / max(1, len(hf)))
            if amp > best_amp:
                best_amp, best_f = amp, float(fr[m][k])
    return best_rms, best_amp, best_f


def image_shift_stats(frames: list[np.ndarray]) -> dict:
    """相邻帧的平移量（相位相关，亚像素），反映画面抖动/运动连续性。"""
    import cv2
    if len(frames) < 5:
        return {"error": "too few frames"}
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    shifts = []
    for a, b in zip(grays, grays[1:]):
        win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
        shifts.append((float(dx), float(dy), float(resp)))
    mags = [float(np.hypot(s[0], s[1])) for s in shifts]
    resp = [s[2] for s in shifts]
    return {
        "n_pairs": len(shifts),
        "shift_median_px": round(float(np.median(mags)), 3),
        "shift_p95_px": round(float(np.percentile(mags, 95)), 3),
        "shift_max_px": round(float(np.max(mags)), 3),
        "shift_series": [round(m, 2) for m in mags],
        "resp_median": round(float(np.median(resp)), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance-mm", type=float, default=60.0)
    ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--out", default="debug/jitter")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from robot import PiperCommander, recover_joint_limits
    from robot.ik import fk
    from drivers.depth_camera import DepthCamera

    with open("configs/robot_control.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg_big = json.loads(json.dumps(cfg))
    cfg_big["limits"]["max_step_mm"] = 90.0
    cfg_big["limits"]["max_step_deg"] = 20.0

    report: dict = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "distance_mm": args.distance_mm, "speed": args.speed, "runs": {}}

    def run_case(name: str, action_fn) -> None:
        with PiperCommander(config=cfg_big, can="can0") as arm:
            arm.connect(); arm.reset_abort(); arm.enable()
            try:
                recover_joint_limits(arm, speed=5)
            except Exception:  # noqa: BLE001
                pass
            arm.hold(seconds=0.5, speed=args.speed)
            cam = DepthCamera(640, 480, 30); cam.start()
            probe = Probe(arm, cam)
            probe.start()
            stop_grab = threading.Event()

            def grab() -> None:
                while not stop_grab.is_set():
                    fr = cam.read(timeout=1.0)
                    if fr is not None:
                        probe.frames.append(fr[0].copy())

            gt = threading.Thread(target=grab, daemon=True)
            gt.start()
            t0 = time.monotonic()
            try:
                action_fn(arm)
            finally:
                elapsed = time.monotonic() - t0
                time.sleep(0.2)
                stop_grab.set(); gt.join(timeout=1.0)
                t, pose, joints, ns = probe.stop()
                cam.stop()
            arm.standby()

        keep = np.concatenate(([True], np.diff(ns) > 0)) if len(ns) else np.array([], dtype=bool)
        if keep.size:
            pose, joints = pose[keep], joints[keep]
        fk_pose = np.array([fk(j) for j in joints]) if len(joints) else np.zeros((0, 6))
        # 只分析运动窗口（用位姿位移判断）
        if len(pose) > 100:
            d = np.linalg.norm(pose[:, :3] - pose[0, :3], axis=1)
            idx = np.nonzero(d > 2.0)[0]
            i0 = max(0, int(idx[0]) - 40) if idx.size else 0
            i1 = min(len(pose), int(idx[-1]) + 60) if idx.size else len(pose)
        else:
            i0, i1 = 0, len(pose)
        seg_pose = pose[i0:i1]
        seg_fk = fk_pose[i0:i1]
        r_p, a_p, f_p = hf_metric(seg_pose[:, :3])
        r_f, a_f, f_f = hf_metric(seg_fk[:, :3])
        r_j, a_j, f_j = hf_metric(np.array([fk(j)[3:] for j in joints[i0:i1]])) if len(seg_fk) else (0, 0, 0)
        img = image_shift_stats(probe.frames)
        report["runs"][name] = {
            "wall_s": round(elapsed, 2),
            "samples": int(len(seg_pose)),
            "end_pose_hf_rms_mm": round(r_p, 4),
            "end_pose_33hz_amp_mm": round(a_p, 4),
            "end_pose_peak_hz": round(f_p, 2),
            "fk_hf_rms_mm": round(r_f, 4),
            "fk_33hz_amp_mm": round(a_f, 4),
            "fk_peak_hz": round(f_f, 2),
            "fk_rot_hf_rms_deg": round(r_j, 4),
            "camera": img,
        }
        print(f"[probe] {name}: end_pose HF={r_p:.4f}mm peak={f_p:.1f}Hz | "
              f"FK HF={r_f:.4f}mm peak={f_f:.1f}Hz | "
              f"相机帧间位移 med={img.get('shift_median_px')}px p95={img.get('shift_p95_px')}px",
              flush=True)

    # 1) 静止（无运动）：基线
    run_case("static", lambda arm: time.sleep(3.0))
    # 2) 位置伺服 60mm
    with PiperCommander(config=cfg_big, can="can0") as a0:
        a0.connect(); a0.reset_abort(); a0.enable()
        a0.hold(seconds=0.4, speed=args.speed)
        st = a0.read_state()
        base = np.array(st.pose()); tgt = base.copy(); tgt[1] += args.distance_mm
        a0.standby()
    run_case("servo_60mm", lambda arm: arm.move_pose(*tgt, speed_percent=args.speed))
    # 3) 回原位后，连续流 100Hz
    def stream(arm):
        from robot.profile import plan_duration, quintic, interpolate
        from robot.ik import pose_delta
        cur = np.array(arm.read_state().pose())
        dur = plan_duration(cur, tgt, max_speed_mm_s=90.0, min_duration_s=0.4)
        spd = arm.safety.check_speed(args.speed)
        arm.set_mode(0x00, spd)
        t0 = time.monotonic(); last_hb = -1e9; nxt = time.perf_counter()
        while True:
            now = time.monotonic(); t = now - t0
            if now - last_hb > 0.1:
                arm._send_motionctrl(0x01, 0x00, spd); last_hb = now
            if t >= dur:
                arm._send_endpose(tgt)
                st_now = arm.read_state()
                if pose_delta(st_now.pose(), tgt)[0] <= 2.0 or t > dur + 4:
                    break
            else:
                arm._send_endpose(interpolate(cur, tgt, quintic(t / dur)))
            nxt += 0.01
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.perf_counter()
    run_case("stream_100hz", stream)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(args.out, f"probe_{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"\n[probe] 报告: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
