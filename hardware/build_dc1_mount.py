#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DC1 → 1/4-20 支架 转接底座：参数化生成 STL + 预览图（与 dc1_mount.scad 同一套参数）。

用法：
    python3 hardware/build_dc1_mount.py                # 输出占位尺寸的草稿 STL
    python3 hardware/build_dc1_mount.py --m3-spacing 32 --nut-af 11.1 --nut-t 5.6 \
        --out hardware/out/dc1_mount_final.stl         # 用实测值出最终件

注意：m3_spacing 必须实测（相机背面两 M3 孔中心距），不要用默认值直接打印。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from manifold3d import Manifold

ROOT = Path(__file__).resolve().parents[1]


def build(p) -> Manifold:
    # ---- 转接板（圆角矩形，用凸包近似圆角）----
    r = p.corner_r
    hx, hy = p.plate_l / 2 - r, p.plate_w / 2 - r
    corners = [Manifold.cylinder(p.plate_t, r, r, 48, True).translate([x, y, p.plate_t / 2])
               for x in (-hx, hx) for y in (-hy, hy)]
    plate = Manifold.batch_hull(corners)
    # ---- 螺母凸台 ----
    boss = Manifold.cylinder(p.boss_h, p.boss_d / 2, p.boss_d / 2, 64, True).translate(
        [0, 0, -p.boss_h / 2])
    body = plate + boss
    # ---- 两个 M3 沉头孔 ----
    cs_h = (p.m3_cs_d - p.m3_d) / 2 / np.tan(np.radians(p.m3_cs_a / 2))
    holes = []
    for sx in (-1, 1):
        x = sx * p.m3_spacing / 2
        y = p.m3_offset_y
        cone = Manifold.cylinder(cs_h, p.m3_d / 2, p.m3_cs_d / 2, 64, True).translate(
            [x, y, cs_h / 2])
        thru = Manifold.cylinder(p.plate_t + 1, p.m3_d / 2, p.m3_d / 2, 64, True).translate(
            [x, y, cs_h + (p.plate_t + 1) / 2])
        holes += [cone, thru]
    # ---- 螺母槽 + 螺柱过孔 + 顶部倒角 ----
    r_hex = p.nut_af / (2 * np.cos(np.radians(30)))
    nut_h = p.nut_t + p.nut_depth_clear
    nut = Manifold.cylinder(nut_h, r_hex, r_hex, 6, True).translate([0, 0, -p.boss_h + nut_h / 2])
    stud_h = p.boss_h + p.plate_t + 2
    stud = Manifold.cylinder(stud_h, p.stud_d / 2, p.stud_d / 2, 64, True).translate(
        [0, 0, -p.boss_h + stud_h / 2])
    cham = Manifold.cylinder(1.2, r_hex + 1.2, r_hex, 6, True).translate(
        [0, 0, -p.boss_h + nut_h + 0.6])
    part = body
    for h in holes + [nut, stud, cham]:
        part = part - h
    # 放平：底面在 z=0
    return part.translate([0, 0, p.boss_h])


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 DC1 转接底座 STL")
    # ★ 需要实测
    ap.add_argument("--m3-spacing", type=float, default=30.0,
                    help="★实测：相机背面两 M3 孔中心距 (mm)")
    ap.add_argument("--m3-offset-y", type=float, default=0.0,
                    help="★实测：两孔相对背面中心的上下偏移 (mm)")
    ap.add_argument("--nut-af", type=float, default=11.1, help="★实测：1/4-20 六角螺母对边宽 (mm)")
    ap.add_argument("--nut-t", type=float, default=5.6, help="★实测：六角螺母厚度 (mm)")
    # 可调
    ap.add_argument("--plate-l", type=float, default=46.0)
    ap.add_argument("--plate-w", type=float, default=20.0)
    ap.add_argument("--plate-t", type=float, default=5.0)
    ap.add_argument("--corner-r", type=float, default=3.0)
    ap.add_argument("--m3-d", type=float, default=3.4)
    ap.add_argument("--m3-cs-d", type=float, default=6.4)
    ap.add_argument("--m3-cs-a", type=float, default=90.0)
    ap.add_argument("--boss-d", type=float, default=17.0)
    ap.add_argument("--boss-h", type=float, default=7.0)
    ap.add_argument("--stud-d", type=float, default=7.2)
    ap.add_argument("--nut-depth-clear", type=float, default=0.3,
                    help="螺母槽深度余量 (mm)")
    ap.add_argument("--out", default=str(ROOT / "hardware/out/dc1_mount_draft.stl"))
    ap.add_argument("--preview", default=None, help="预览 PNG 路径（默认与 STL 同名）")
    args = ap.parse_args()

    part = build(args)
    mesh = part.to_mesh()
    (verts, faces), = [(np.asarray(mesh.vert_properties), np.asarray(mesh.tri_verts))]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 写二进制 STL
    tri = verts[faces]
    header = b"DC1 mount draft" .ljust(80, b" ")
    with out.open("wb") as f:
        f.write(header)
        f.write(np.uint32(len(faces)).tobytes())
        rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        rec["n"] = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
        rec["v"] = tri
        f.write(rec.tobytes())

    bbox = verts.max(0) - verts.min(0)
    print(f"STL 已生成: {out}")
    print(f"  三角面: {len(faces)} | 包围盒: {bbox[0]:.1f} x {bbox[1]:.1f} x {bbox[2]:.1f} mm")
    print(f"  ★ 关键参数: M3 孔距={args.m3_spacing}mm 螺母AF={args.nut_af}mm 螺母厚={args.nut_t}mm")

    # 预览图
    prev = Path(args.preview) if args.preview else out.with_suffix(".png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig = plt.figure(figsize=(10, 7), dpi=150)
        ax = fig.add_subplot(111, projection="3d")
        tri_v = tri
        coll = Poly3DCollection(tri_v, facecolor="#8fb3d9", edgecolor="#33465c",
                                linewidth=0.08, alpha=1.0)
        ax.add_collection3d(coll)
        lo, hi = verts.min(0), verts.max(0)
        ctr = (lo + hi) / 2
        rad = max(hi - lo) * 0.6
        ax.set_xlim(ctr[0] - rad, ctr[0] + rad)
        ax.set_ylim(ctr[1] - rad, ctr[1] + rad)
        ax.set_zlim(ctr[2] - rad, ctr[2] + rad)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=28, azim=-50)
        ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
        ax.set_title(f"DC1 -> 1/4-20 mount (M3 spacing {args.m3_spacing:g} mm, draft)")
        fig.tight_layout()
        fig.savefig(prev)
        print(f"预览图: {prev}")
    except Exception as exc:  # noqa: BLE001
        print(f"预览图生成失败（不影响 STL）: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
