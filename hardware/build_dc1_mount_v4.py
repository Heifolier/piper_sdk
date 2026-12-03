#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DC1 → 1/4-20 支架 转接底座 v4

结构（XZ 剖面）::

        相机 ─────────────────────────
        ┌──────────────────────────────┐ ← 上板 2mm（平顶，相机安装面）
        │          凹槽(放螺母)          │
        └──┐     ┌──────────────┐   ┌──┘
          │     │   中间凸台    │   │     ← 两侧下方完全镂空（螺丝头露在下面）
          │     └──────────────┘   │
          └───────┐        ┌───────┘
                  │ 1/4 螺柱 │          ← 从下往上拧进螺母
                  └─────────┘

* 两侧：2mm 薄板 + 下方镂空（M3 直通孔，螺丝头在下面）
* 中间：凸台，**从上方挖螺母槽**（螺母从上往下放，好装配），槽底留 2mm 供螺柱穿过
* 1/4 螺柱从下往上穿过槽底、拧进螺母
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
    # 上板（顶部 2mm）
    z0 = p.total_h - p.plate_t
    corners = [Manifold.cylinder(p.plate_t, r, r, 48, True).translate(
        [x, y, z0 + p.plate_t / 2]) for x in (-hx, hx) for y in (-hy, hy)]
    plate = Manifold.batch_hull(corners)
    # 中间凸台（从底到顶）
    tower = Manifold.cylinder(p.total_h, p.tower_d / 2, p.tower_d / 2, 64, True).translate(
        [0, 0, p.total_h / 2])
    part = plate + tower

    # 螺母槽：从顶面往下（六角），槽底 = nut_t + clear 以下
    r_hex = p.nut_af / (2 * np.cos(np.radians(30)))
    # 螺母槽深度：默认只装螺母；厚板用深槽，让螺母落到底部附近（否则 1/4 螺柱够不着）
    nut_h = (p.pocket_depth if p.pocket_depth and p.pocket_depth > 0
             else p.nut_t + p.nut_clear)
    floor = p.total_h - nut_h
    if floor < p.mid_floor:
        raise ValueError(f"槽太深：总高 {p.total_h} - 螺母槽 {nut_h} = {floor:.1f}mm "
                         f"< 要求的槽底厚 {p.mid_floor}mm")
    part = part - Manifold.cylinder(nut_h + 0.5, r_hex, r_hex, 6, True).translate(
        [0, 0, floor + (nut_h + 0.5) / 2])
    # 槽口 45° 导角（便于放螺母 / 打印）
    part = part - Manifold.cylinder(1.0, r_hex + 0.9, r_hex, 6, True).translate(
        [0, 0, p.total_h - 0.5])

    # 1/4 螺柱孔：从底面到槽底
    part = part - Manifold.cylinder(floor + 0.5, p.stud_d / 2, p.stud_d / 2, 64, True).translate(
        [0, 0, (floor + 0.5) / 2])

    # 两侧 M3 通孔（可选沉孔：让短螺丝也能用）
    for sx in (-1, 1):
        x, y = sx * p.m3_spacing / 2, p.m3_offset_y
        part = part - Manifold.cylinder(p.plate_t + 1, p.m3_d / 2, p.m3_d / 2, 64, True).translate(
            [x, y, z0 + (p.plate_t + 1) / 2])
        if p.m3_counterbore > 0:
            part = part - Manifold.cylinder(p.m3_counterbore + 0.05, p.m3_cb_d / 2,
                                            p.m3_cb_d / 2, 64, True).translate(
                [x, y, z0 + (p.m3_counterbore + 0.05) / 2])
    return part


def write_stl(part: Manifold, out: Path) -> None:
    mesh = part.to_mesh()
    verts = np.asarray(mesh.vert_properties); faces = np.asarray(mesh.tri_verts)
    tri = verts[faces]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(b"DC1 mount v4".ljust(80, b" "))
        f.write(np.uint32(len(faces)).tobytes())
        rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        rec["n"] = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
        rec["v"] = tri
        f.write(rec.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description="DC1 转接底座 v4：两侧下方镂空 + 中间上方凹槽")
    ap.add_argument("--m3-spacing", type=float, default=30.0, help="★实测：M3 孔中心距")
    ap.add_argument("--m3-offset-y", type=float, default=0.0)
    ap.add_argument("--nut-af", type=float, default=11.1, help="六角螺母对边宽")
    ap.add_argument("--nut-t", type=float, default=5.6, help="螺母厚度")
    ap.add_argument("--nut-clear", type=float, default=0.4)
    ap.add_argument("--pocket-depth", type=float, default=0.0,
                    help="六角槽深度（0=螺母厚+余量；厚板建议 total_h-mid_floor，让螺母落到底部）")
    ap.add_argument("--plate-t", type=float, default=2.0, help="上板厚度")
    ap.add_argument("--plate-w", type=float, default=22.0)
    ap.add_argument("--total-h", type=float, default=8.0, help="总高（= 槽底厚 + 螺母槽）")
    ap.add_argument("--mid-floor", type=float, default=2.0, help="螺母槽底厚度（螺柱穿过）")
    ap.add_argument("--tower-d", type=float, default=18.0)
    ap.add_argument("--corner-r", type=float, default=3.0)
    ap.add_argument("--m3-d", type=float, default=3.4)
    ap.add_argument("--m3-counterbore", type=float, default=0.0,
                    help="M3 沉孔深度（0=直通；设 2.0 可继续用 M3x6 短螺丝）")
    ap.add_argument("--m3-cb-d", type=float, default=6.6, help="M3 沉孔直径")
    ap.add_argument("--stud-d", type=float, default=7.2)
    ap.add_argument("--out", default=str(ROOT / "hardware/out/dc1_mount_v4_draft.stl"))
    args = ap.parse_args()
    args.plate_l = args.m3_spacing + 14.0
    if args.total_h is None:
        args.total_h = args.mid_floor + args.nut_t + args.nut_clear

    part = build(args)
    out = Path(args.out)
    write_stl(part, out)
    verts = np.asarray(part.to_mesh().vert_properties)
    bbox = verts.max(0) - verts.min(0)
    print(f"STL: {out}")
    print(f"  尺寸: {bbox[0]:.1f} x {bbox[1]:.1f} x {bbox[2]:.1f} mm")
    print(f"  上板={args.plate_t}mm 总高={args.total_h}mm 槽底={args.total_h - args.nut_t - args.nut_clear:.1f}mm")
    if args.m3_counterbore > 0:
        print(f"  螺丝：M3x6 盘头（穿 {args.plate_t - args.m3_counterbore:.1f}mm 有效板厚，"
              f"沉孔深 {args.m3_counterbore}mm）")
    else:
        print(f"  螺丝：M3x{int(args.plate_t + 3)} 盘头（穿 {args.plate_t}mm 板）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
