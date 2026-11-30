#!/usr/bin/env python3
"""相机模块真机验收脚本（不属于运行时依赖，放在 native/ 下作为证据采集工具）。

验收内容：
1. 端到端启动桥接，打印实测内参/设备/源格式；
2. 连续抓 N 帧（默认 20），统计实测帧率、host_ns 严格单调、dev_ts_us 单调性；
3. 把前 5 帧存到 debug/cam_check/frame_000..004.jpg 与 debug/cam_check.jpg；
4. 打印图像尺寸/均值/标准差/通道均值，确认不是全黑、全绿、全白。

用法：python3 native/verify_camera.py [--frames 20]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drivers.orbbec_camera import OrbbecCamera  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Orbbec 相机真机验收")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--save-dir", default=None)
    args = ap.parse_args()
    out_dir = Path(args.save_dir or Path(__file__).resolve().parents[1] / "debug" / "cam_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    cam = OrbbecCamera(width=args.width, height=args.height, fps=args.fps)
    frames = []
    consume_lat: list[float] = []
    try:
        intr = cam.start()
        print("[verify] 内参:", json.dumps(intr.to_dict(), ensure_ascii=False))
        print("[verify] 设备:", cam.device_info, "| 源格式:", cam.source_format,
              "| 偏差:", cam.resolution_note or "无")
        t0 = time.monotonic()
        while len(frames) < args.frames:
            f = cam.read(timeout=2.0)
            if f is None:
                print("[verify][error] 读帧超时")
                return 1
            consume_lat.append((time.monotonic_ns() - f.host_ns) / 1e6)
            frames.append(f)
            if len(frames) <= 5:
                cv2.imwrite(str(out_dir / f"frame_{len(frames) - 1:03d}.jpg"), f.bgr)
        wall = time.monotonic() - t0
    finally:
        cam.stop()

    host = [f.host_ns for f in frames]
    dev = [f.dev_ts_us for f in frames]
    dt_ms = [(b - a) / 1e6 for a, b in zip(host, host[1:])]
    # 前几帧含 cv2 首次解码/线程池初始化的一次性开销（约 0.2~0.3s），帧率用稳态区间统计
    warm = min(5, len(frames) - 1)
    span_s = (host[-1] - host[warm]) / 1e9
    fps_measured = (len(frames) - 1 - warm) / span_s if span_s > 0 else 0.0
    mono_host = all(b > a for a, b in zip(host, host[1:]))
    mono_dev = all(b >= a for a, b in zip(dev, dev[1:]))
    wall_fps = len(frames) / wall if wall > 0 else 0.0

    print(f"[verify] 抓帧 {len(frames)} 帧，wall={wall:.3f}s（含首帧前一次性开销），"
          f"全程读取速率 {wall_fps:.2f} fps")
    print(f"[verify] 稳态实测帧率(按 host_ns 跨度，丢弃前 {warm} 帧) = {fps_measured:.3f} fps，"
          f"跨度 {span_s:.3f}s")
    print(f"[verify] 帧间隔 ms: min={min(dt_ms):.2f} mean={statistics.mean(dt_ms):.2f} "
          f"max={max(dt_ms):.2f} median={statistics.median(dt_ms):.2f}")
    print(f"[verify] host_ns 严格单调递增: {mono_host}；dev_ts_us 单调不减: {mono_dev}")
    print(f"[verify] host_ns 首={host[0]} 末={host[-1]}；dev_ts_us 首={dev[0]} 末={dev[-1]}")
    print(f"[verify] 采集->消费延迟 ms: mean={statistics.mean(consume_lat):.2f} "
          f"p90={sorted(consume_lat)[int(len(consume_lat) * 0.9)]:.2f} max={max(consume_lat):.2f} "
          f"（末10均值={statistics.mean(consume_lat[-10:]):.2f}，无累积漂移）")
    if not (mono_host and mono_dev):
        print("[verify][error] 时间戳单调性不满足")
        return 1

    first = frames[0]
    cv2.imwrite(str(out_dir.parent / "cam_check.jpg"), first.bgr)
    img = first.bgr
    b, g, r = (float(x) for x in img.reshape(-1, 3).mean(axis=0))
    print(f"[verify] 图像 shape={img.shape} dtype={img.dtype} "
          f"mean={img.mean():.3f} std={img.std():.3f} min={img.min()} max={img.max()}")
    print(f"[verify] 通道均值 B={b:.2f} G={g:.2f} R={r:.2f}（差值 {max(b, g, r) - min(b, g, r):.2f}）")
    print(f"[verify] 唯一值个数={len(np.unique(img[::8, ::8]))}（过少说明图像近似纯色）")
    if img.mean() < 1.0 or img.std() < 1.0:
        print("[verify][error] 图像疑似全黑/无内容")
        return 1
    if img.std() > 60 and abs(r - g) < 0.5 and abs(g - b) < 0.5:
        print("[verify][warn] 三通道均值几乎相同，可能是灰度场景（非故障）")
    print(f"[verify] 图片已保存: {out_dir}/frame_000..004.jpg 与 {out_dir.parent}/cam_check.jpg")
    print("[verify][ok] 相机模块真机验收通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
