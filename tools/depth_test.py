#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""相机深度自检：列出所有 Orbbec 相机，逐一开深度流采 30 帧，报告有效率。

用法：
    python3 tools/depth_test.py
    python3 tools/depth_test.py --serial CC1Z862006E   # 只测指定相机
    python3 tools/depth_test.py --frames 50
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def list_serials() -> list[str]:
    """用桥接 --list 拿到所有设备序列号。"""
    import subprocess

    bridge = ROOT / "native" / "build" / "orbbec_bridge"
    if not bridge.is_file():
        return []
    env = os.environ.copy()
    sdk = os.environ.get("ORBBEC_SDK_DIR", "")
    if sdk:
        env["LD_LIBRARY_PATH"] = sdk + "/SDK/lib:" + env.get("LD_LIBRARY_PATH", "")
    try:
        out = subprocess.run([str(bridge), "--list"], capture_output=True, text=True,
                             timeout=20, env=env).stdout
        import json
        data = json.loads(out.strip().splitlines()[-1])
        return [d["serial"] for d in data.get("devices", []) if d.get("serial")]
    except Exception:  # noqa: BLE001
        return []


def main() -> int:
    ap = argparse.ArgumentParser(description="深度自检（多相机）")
    ap.add_argument("--serial", default=None, help="只测指定序列号")
    ap.add_argument("--frames", type=int, default=30)
    args = ap.parse_args()

    from drivers.depth_camera import DepthCamera

    serials = [args.serial] if args.serial else list_serials()
    if not serials:
        print("[depth_test] 没找到相机（桥接 --list 为空）")
        return 2
    print("[depth_test] 待测相机: %s" % ", ".join(serials))
    bad = []
    for sn in serials:
        ok_frames, total = 0, 0
        stats = []
        try:
            cam = DepthCamera(640, 480, 30, serial=sn)
            cam.start()
            try:
                for _ in range(args.frames):
                    bgr, depth, _seq = cam.read(timeout=3.0)
                    v = (depth > 0)
                    ratio = float(v.mean())
                    total += 1
                    stats.append(ratio)
                    if ratio > 0.2:
                        ok_frames += 1
                    if v.any():
                        pass
                    else:
                        pass
            finally:
                cam.stop()
        except Exception as exc:  # noqa: BLE001
            print("[depth_test] %s 打开失败: %s" % (sn, str(exc)[:120]))
            bad.append(sn)
            continue
        mean_ratio = 100.0 * float(np.mean(stats)) if stats else 0.0
        print("[depth_test] %s: %d/%d 帧有深度（平均有效 %.1f%%）" % (
            sn, ok_frames, total, mean_ratio))
        if ok_frames == 0:
            bad.append(sn)
    print()
    if bad:
        print("[depth_test] ❌ 深度异常: %s" % ", ".join(bad))
        return 1
    print("[depth_test] ✅ 所有相机深度正常")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
