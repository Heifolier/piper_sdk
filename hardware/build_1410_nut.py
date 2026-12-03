#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""打印用 1/4-20 塑料六角螺母（配 DC1 转接件的六角槽）

设计要点：
* 对边 AF 10.8mm（槽是 11.1，留 0.3 装配间隙）
* 高度 4mm（槽深 6mm → 螺母比槽低 2mm，不会顶到相机）
* 中间底孔 5.3mm（1/4-20 的标准攻丝底孔 5.35mm，略小让塑料被挤出成型）
  - 直接拧到支架钢螺柱上，PA6-CF 会冷挤压成型螺纹
  - 若太紧：用 1/4-20 丝锥过一遍；若太松：缠生料带或点一点胶

用法：
    python3 hardware/build_1410_nut.py --out hardware/out/nut_1410_4mm.stl
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from manifold3d import Manifold

ROOT = Path(__file__).resolve().parents[1]


def build(p) -> Manifold:
    body = Manifold.cylinder(p.height, p.af / (2 * np.cos(np.radians(30))),
                             p.af / (2 * np.cos(np.radians(30))), 6, True).translate(
        [0, 0, p.height / 2])
    # 中间底孔
    body = body - Manifold.cylinder(p.height + 1, p.pilot_d / 2, p.pilot_d / 2, 64, True).translate(
        [0, 0, p.height / 2])
    # 上下 45° 倒角（便于拧入 / 打印）
    r_hex = p.af / (2 * np.cos(np.radians(30)))
    if p.chamfer > 0:
        # 顶部/底部 45° 倒角（只削边缘）
        body = body - Manifold.cylinder(p.chamfer, r_hex, r_hex - p.chamfer, 64, True).translate(
            [0, 0, p.height - p.chamfer / 2])
        body = body - Manifold.cylinder(p.chamfer, r_hex - p.chamfer, r_hex, 64, True).translate(
            [0, 0, p.chamfer / 2])
    return body


def main() -> int:
    ap = argparse.ArgumentParser(description="打印用 1/4-20 六角螺母")
    ap.add_argument("--af", type=float, default=10.8, help="对边宽（槽 11.1，留 0.3 间隙）")
    ap.add_argument("--height", type=float, default=4.0, help="螺母高度（槽深 6mm）")
    ap.add_argument("--pilot-d", type=float, default=5.3, help="1/4-20 底孔直径")
    ap.add_argument("--chamfer", type=float, default=0.2)
    ap.add_argument("--out", default=str(ROOT / "hardware/out/nut_1410_4mm.stl"))
    args = ap.parse_args()

    part = build(args)
    mesh = part.to_mesh()
    verts = np.asarray(mesh.vert_properties); faces = np.asarray(mesh.tri_verts)
    tri = verts[faces]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(b"1/4-20 printed nut".ljust(80, b" "))
        f.write(np.uint32(len(faces)).tobytes())
        rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        rec["n"] = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
        rec["v"] = tri
        f.write(rec.tobytes())
    bbox = verts.max(0) - verts.min(0)
    print(f"STL: {out}")
    print(f"  尺寸: {bbox[0]:.1f} x {bbox[1]:.1f} x {bbox[2]:.1f} mm | 对边 {args.af}mm 高 {args.height}mm")
    print(f"  底孔 Ø{args.pilot_d}mm（1/4-20 攻丝底孔 5.35，略小便于成型）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
