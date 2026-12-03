#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DC1 相机转接底座 v5：中间下方直接留 1/4-20 内螺纹孔，上方不镂空

结构（XZ 剖面）::

        相机 ─────────────────────────
        ┌──────────────────────────────┐ ← 上板 2mm（相机安装面，M3×6 直通孔）
        │        中间实心（上方不挖）      │
        └──────┐              ┌────────┘
               │  Ø18 凸台    │             ← 两侧下方镂空（不变）
               │  ┌────────┐  │
               └──┤1/4-20 内螺纹孔├──┘       ← 直接从下方拧到支架螺柱上
                  └────────┘

* 不打印螺母、不需要六角槽、不需要上方凹槽
* 中间下方是 1/4-20 内螺纹（默认按攻丝底孔 Ø5.4 × 6mm 深打印；
  可直接用钢螺柱自攻成型，或先用 1/4-20 丝锥过一遍）
* 两侧下方仍然镂空；M3 孔距等尺寸不变

用法：
    python3 hardware/build_dc1_mount_v5.py --m3-spacing 45 --out hardware/out/dc1_mount_v5.stl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from manifold3d import Manifold

ROOT = Path(__file__).resolve().parents[1]


def build(p) -> Manifold:
    r = p.corner_r
    hx, hy = p.plate_l / 2 - r, p.plate_w / 2 - r
    z0 = p.total_h - p.plate_t
    corners = [Manifold.cylinder(p.plate_t, r, r, 48, True).translate(
        [x, y, z0 + p.plate_t / 2]) for x in (-hx, hx) for y in (-hy, hy)]
    plate = Manifold.batch_hull(corners)
    tower = Manifold.cylinder(p.total_h, p.tower_d / 2, p.tower_d / 2, 64, True).translate(
        [0, 0, p.total_h / 2])
    part = plate + tower

    # 中间下方：1/4-20 内螺纹孔（盲孔）
    depth = min(p.hole_depth, p.total_h - p.plate_t)   # 不穿透上板
    part = part - Manifold.cylinder(depth + 0.5, p.hole_d / 2, p.hole_d / 2, 64, True).translate(
        [0, 0, (depth + 0.5) / 2])
    # 孔口 45° 倒角（便于对螺纹）
    part = part - Manifold.cylinder(0.8, p.hole_d / 2 + 0.8, p.hole_d / 2, 64, True).translate(
        [0, 0, 0.4])

    # 两侧 M3 通孔（穿 2mm 上板）
    for sx in (-1, 1):
        x, y = sx * p.m3_spacing / 2, p.m3_offset_y
        part = part - Manifold.cylinder(p.plate_t + 1, p.m3_d / 2, p.m3_d / 2, 64, True).translate(
            [x, y, z0 + (p.plate_t + 1) / 2])
    return part


def write_stl(part: Manifold, out: Path) -> None:
    mesh = part.to_mesh()
    verts = np.asarray(mesh.vert_properties); faces = np.asarray(mesh.tri_verts)
    tri = verts[faces]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(b"DC1 mount v5".ljust(80, b" "))
        f.write(np.uint32(len(faces)).tobytes())
        rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        rec["n"] = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
        rec["v"] = tri
        f.write(rec.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description="DC1 转接底座 v5：中间下方 1/4-20 内螺纹孔")
    ap.add_argument("--m3-spacing", type=float, default=45.0, help="M3 孔中心距")
    ap.add_argument("--m3-offset-y", type=float, default=0.0)
    ap.add_argument("--plate-t", type=float, default=2.0, help="上板厚度")
    ap.add_argument("--plate-w", type=float, default=22.0)
    ap.add_argument("--total-h", type=float, default=8.0, help="总高")
    ap.add_argument("--tower-d", type=float, default=18.0)
    ap.add_argument("--corner-r", type=float, default=3.0)
    ap.add_argument("--m3-d", type=float, default=3.4)
    ap.add_argument("--hole-d", type=float, default=5.4,
                    help="1/4-20 内螺纹底孔直径（攻丝底孔 5.35；自攻可 5.4）")
    ap.add_argument("--hole-depth", type=float, default=6.0, help="螺纹孔深度")
    ap.add_argument("--out", default=str(ROOT / "hardware/out/dc1_mount_v5.stl"))
    args = ap.parse_args()
    args.plate_l = args.m3_spacing + 14.0
    if args.total_h - args.plate_t < 2.0:
        raise SystemExit("总高太小：上板下要留至少 2mm 厚的中部")

    part = build(args)
    out = Path(args.out)
    write_stl(part, out)
    verts = np.asarray(part.to_mesh().vert_properties)
    bbox = verts.max(0) - verts.min(0)
    depth = min(args.hole_depth, args.total_h - args.plate_t)
    print(f"STL: {out}")
    print(f"  尺寸: {bbox[0]:.1f} x {bbox[1]:.1f} x {bbox[2]:.1f} mm")
    print(f"  1/4-20 内螺纹孔: Ø{args.hole_d} × {depth:.1f}mm 深（约 {depth/1.27:.1f} 牙）")
    print(f"  上板 {args.plate_t}mm（M3×6 直通孔）| 两侧下方镂空")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
