#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真机 A/B：分段运动 vs 平滑运动（量化对比卡顿程度）。

对同一段直线位移，分别用
  A) 分段模式：`move_pose` 按 ≤25mm 一段、每段等停稳（旧行为）
  B) 平滑模式：`move_pose_smooth`（连续 100Hz 轨迹流 + 五次速度曲线）
执行，并在运动全程以 50Hz 采样末端位姿，计算：

  * 总耗时
  * 运动中的"停顿"次数（速度 < 3mm/s 且处于运动中段）
  * 最大/均方 加速度（mm/s²，直接反映一顿一顿的冲击）
  * 最大速度、轨迹位移

用法（机器人主机，机械臂需在安全空旷位置）：
    python3 scripts/motion_smooth_bench.py --distance-mm 120 --speed 10
    python3 scripts/motion_smooth_bench.py --axis y --distance-mm 80 --no-segmented
输出：debug/smooth_bench/report_<时间戳>.json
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

STOP_SPEED_MM_S = 3.0


class PoseRecorder:
    """50Hz 位姿采样线程（记录 t 与 xyz，用于速度/加速度分析）。"""

    def __init__(self, arm, hz: float = 50.0) -> None:
        self.arm = arm
        self.period = 1.0 / hz
        self.samples: list[tuple[float, float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self.samples.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            st = self.arm.read_state()
            if st is not None:
                self.samples.append((time.monotonic(), st.x_mm, st.y_mm, st.z_mm))
            time.sleep(self.period)

    def stop(self) -> list[tuple[float, float, float, float]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return list(self.samples)


def analyse(samples: list[tuple[float, float, float, float]]) -> dict:
    """从位姿时间序列算速度/加速度指标。"""
    if len(samples) < 5:
        return {"error": "too few samples"}
    t = np.array([s[0] for s in samples])
    p = np.array([[s[1], s[2], s[3]] for s in samples])
    dt = np.diff(t)
    good = dt > 1e-6
    if good.sum() < 3:
        return {"error": "no valid dt"}
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(dt, 1e-6)  # mm/s
    tv = t[:-1][good]
    v = v[good]
    if len(v) < 3:
        return {"error": "too few velocity samples"}
    a = np.diff(v) / np.maximum(np.diff(tv), 1e-6)  # mm/s^2
    # 运动区间：速度首次超过 10% 峰值的时刻 ~ 最后一次低于 10% 的时刻
    thresh = max(5.0, 0.1 * float(np.max(v)))
    moving = np.nonzero(v > thresh)[0]
    if moving.size == 0:
        return {"error": "no motion detected"}
    i0, i1 = int(moving[0]), int(moving[-1])
    jitter = v[i0:i1]
    if jitter.size == 0:
        return {"error": "empty motion window"}
    dips = int(np.sum(jitter < STOP_SPEED_MM_S))
    return {
        "samples": int(len(samples)),
        "duration_s": round(float(t[i1] - t[i0]), 3),
        "v_max_mm_s": round(float(np.max(v)), 1),
        "v_mean_mm_s": round(float(np.mean(jitter)), 1),
        "stop_samples": dips,
        "stop_fraction": round(dips / max(1, jitter.size), 3),
        "a_max_mm_s2": round(float(np.max(np.abs(a))), 1),
        "a_rms_mm_s2": round(float(np.sqrt(np.mean(a ** 2))), 1),
        "jerk_max_mm_s3": round(float(np.max(np.abs(np.diff(a) / np.maximum(
            np.diff(tv[:-1]), 1e-6)))), 1) if len(a) > 2 else None,
    }


def segmented_move(arm, target, *, speed: int, max_mm: float = 25.0):
    """旧行为：分段 + 每段等停稳（move_pose 内部 wait_pose 含 settle）。"""
    cur = np.asarray(arm.read_state().pose(), dtype=float)
    tgt = np.asarray(target, dtype=float)
    d = tgt - cur
    n = max(1, int(math.ceil(float(np.linalg.norm(d[:3])) / max_mm)),
            int(math.ceil(float(np.max(np.abs(d[3:]))) / 4.0)))
    for i in range(1, n + 1):
        p = cur + d * (i / n)
        arm.move_pose(float(p[0]), float(p[1]), float(p[2]),
                      float(p[3]), float(p[4]), float(p[5]), speed_percent=speed)
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance-mm", type=float, default=120.0)
    ap.add_argument("--axis", choices=["x", "y", "z"], default="y")
    ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--no-segmented", action="store_true", help="只测平滑模式")
    ap.add_argument("--out", default="debug/smooth_bench")
    args = ap.parse_args()

    from robot import PiperCommander, recover_joint_limits
    from robot.smooth import smooth_enabled

    os.makedirs(args.out, exist_ok=True)
    report: dict = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "distance_mm": args.distance_mm, "axis": args.axis,
                    "speed_percent": args.speed, "runs": {}}
    with PiperCommander(config="configs/robot_control.yaml", can="can0") as arm:
        arm.connect()
        arm.reset_abort()   # 上一轮若因保护中止过，这里人工确认现场安全后解锁
        arm.enable()
        # 起点若贴着/越出关节限位（示教拖出、急停恢复），先把它夹回限位内
        try:
            recover_joint_limits(arm, speed=5)
        except Exception as exc:  # noqa: BLE001
            print("[bench] recover_joint_limits 警告:", str(exc)[:70])
        arm.hold(seconds=0.5, speed=args.speed)
        st = arm.read_state()
        start = np.asarray(st.pose(), dtype=float)
        delta = np.zeros(3)
        delta[{"x": 0, "y": 1, "z": 2}[args.axis]] = args.distance_mm
        target = start.copy()
        target[:3] += delta
        print(f"[bench] 起点 {np.round(start[:3],1)} → 终点 {np.round(target[:3],1)} "
              f"（{args.axis} {args.distance_mm:+.0f}mm, speed {args.speed}%）")
        print(f"[bench] 平滑模式可用: {smooth_enabled(arm)}")

        def run(name: str, fn) -> None:
            rec = PoseRecorder(arm)
            rec.start()
            t0 = time.monotonic()
            try:
                extra = fn()
            finally:
                elapsed = time.monotonic() - t0
                samples = rec.stop()
            metrics = analyse(samples)
            metrics["wall_elapsed_s"] = round(elapsed, 3)
            if isinstance(extra, dict):
                metrics["smooth_result"] = {
                    k: extra.get(k) for k in (
                        "planned_duration_s", "max_follow_dev_mm", "max_follow_dev_deg",
                        "final_error_mm", "final_error_deg", "path_check")
                }
            report["runs"][name] = metrics
            print(f"[bench] {name}: {json.dumps(metrics, ensure_ascii=False)[:400]}")

        # A) 分段
        if not args.no_segmented:
            run("segmented", lambda: segmented_move(arm, target, speed=args.speed))
            time.sleep(1.0)
            segmented_move(arm, start, speed=args.speed)
            time.sleep(1.0)

        # B) 平滑
        if smooth_enabled(arm):
            run("smooth", lambda: arm.move_pose_smooth(*target, speed_percent=args.speed))
            time.sleep(1.0)
            arm.move_pose_smooth(*start, speed_percent=args.speed)
        else:
            print("[bench] 跳过平滑模式（未启用）")

        # C) 反向平滑（回到起点），确保结束时在原位
        try:
            arm.move_pose_smooth(*start, speed_percent=args.speed)
        except Exception as exc:  # noqa: BLE001
            print("[bench] 回位警告:", str(exc)[:80])
        arm.standby()

    # 汇总对比
    seg = report["runs"].get("segmented") or {}
    sm = report["runs"].get("smooth") or {}
    if seg and sm and "error" not in seg and "error" not in sm:
        report["comparison"] = {
            "duration_ratio_smooth_over_segmented":
                round(sm["duration_s"] / max(1e-6, seg["duration_s"]), 2),
            "stop_samples_segmented": seg["stop_samples"],
            "stop_samples_smooth": sm["stop_samples"],
            "a_max_segmented": seg["a_max_mm_s2"],
            "a_max_smooth": sm["a_max_mm_s2"],
            "a_rms_segmented": seg["a_rms_mm_s2"],
            "a_rms_smooth": sm["a_rms_mm_s2"],
        }
        print("\n===== 对比 =====")
        print(f"耗时: 分段 {seg['wall_elapsed_s']}s vs 平滑 {sm['wall_elapsed_s']}s")
        print(f"运动中停顿采样: 分段 {seg['stop_samples']} vs 平滑 {sm['stop_samples']}")
        print(f"最大加速度: 分段 {seg['a_max_mm_s2']} vs 平滑 {sm['a_max_mm_s2']} mm/s²")
        print(f"RMS 加速度: 分段 {seg['a_rms_mm_s2']} vs 平滑 {sm['a_rms_mm_s2']} mm/s²")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(args.out, f"report_{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"\n[bench] 报告: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
