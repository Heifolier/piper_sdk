#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DC1 → 1/4-20 支架 转接底座 v3（上面一层薄板 + 中间凸台，两侧下方镂空）

结构（XZ 剖面，蓝色=实体）::

        ┌──────────────────────────────┐   ← 上薄板 3mm（相机安装面，含 2×M3 沉孔）
        │                              │
        └──────┐              ┌────────┘
               │   中间凸台  │              ← 凸台 6mm（内含 1/4-20 螺母槽）
               │  (Ø18)      │
               └─────────────┘

好处：
* 螺丝只穿过上方 3mm 薄板（+沉头），**不需要很长**（推荐 M3×8 沉头）
* 两侧下方完全空出来，好装螺丝、也省料
* 螺母藏在中间凸台内，相机装在最上面的板面上，不会顶到螺母

用法：
    python3 hardware/build_dc1_mount_v3.py --m3-spacing 32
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
    # 上薄板（z = hub_h .. hub_h+plate_t）
    corners = [Manifold.cylinder(p.plate_t, r, r, 48, True).translate(
        [x, y, p.hub_h + p.plate_t / 2]) for x in (-hx, hx) for y in (-hy, hy)]
    plate = Manifold.batch_hull(corners)
    # 中间凸台（z = 0 .. hub_h）
    hub = Manifold.cylinder(p.hub_h, p.hub_d / 2, p.hub_d / 2, 64, True).translate(
        [0, 0, p.hub_h / 2])
    part = plate + hub

    # 1/4-20 六角螺母槽（从底面向上）
    r_hex = p.nut_af / (2 * np.cos(np.radians(30)))
    nut_h = p.nut_t + p.nut_clear
    part = part - Manifold.cylinder(nut_h, r_hex, r_hex, 6, True).translate([0, 0, nut_h / 2])
    # 槽口 45° 倒角（便于放螺母 / 打印）
    part = part - Manifold.cylinder(1.0, r_hex, r_hex + 0.8, 6, True).translate([0, 0, 0.5])
    # 螺柱过孔顶端：有凹槽时止于凹槽底；无凹槽（平顶）时止于凸台顶，上板实心挡住螺柱
    floor_z0 = p.hub_h + p.plate_t - p.top_recess_depth
    stud_top = p.hub_h if p.top_recess_depth <= 1e-9 else floor_z0
    part = part - Manifold.cylinder(stud_top + 0.5, p.stud_d / 2, p.stud_d / 2,
                                    64, True).translate([0, 0, (stud_top + 0.5) / 2])

    # 中间凹槽：从上板顶面往下挖，留 recess_floor 的底（防止 1/4 螺柱顶到相机）
    floor_z = p.hub_h + p.plate_t - p.top_recess_depth   # 凹槽底面高度
    if p.countersink and (p.m3_cs_d - p.m3_d) / 2 / np.tan(np.radians(p.m3_cs_a / 2)) > p.plate_t - 0.5:
        raise ValueError(f"上板 {p.plate_t}mm 太薄，放不下沉头；改用直通孔（去掉 --countersink）")
    if p.top_recess_depth > p.plate_t + 1e-6:
        raise ValueError(f"凹槽深于上板：plate_t={p.plate_t}, recess={p.top_recess_depth}")
    if 1e-6 < p.plate_t - p.top_recess_depth < 0.6:
        raise ValueError(f"凹槽底太薄（{p.plate_t - p.top_recess_depth:.2f}mm）："
                         f"要么留 ≥0.6mm 底，要么做成通槽（=plate_t）")
    part = part - Manifold.cylinder(p.top_recess_depth + 0.5, p.top_recess_d / 2,
                                    p.top_recess_d / 2, 64, True).translate(
        [0, 0, floor_z + (p.top_recess_depth + 0.5) / 2])

    # 2×M3 孔（可选沉头；薄板建议直通孔，螺丝头露在板下镂空区）
    cs_h = (p.m3_cs_d - p.m3_d) / 2 / np.tan(np.radians(p.m3_cs_a / 2))
    for sx in (-1, 1):
        x, y = sx * p.m3_spacing / 2, p.m3_offset_y
        z0 = p.hub_h  # 上薄板底面
        if p.countersink:
            part = part - Manifold.cylinder(cs_h, p.m3_cs_d / 2, p.m3_d / 2, 64, True).translate(
                [x, y, z0 + cs_h / 2])
        part = part - Manifold.cylinder(p.plate_t + 1, p.m3_d / 2, p.m3_d / 2, 64, True).translate(
            [x, y, z0 + (p.plate_t + 1) / 2])
    return part


def write_stl(part: Manifold, out: Path) -> None:
    mesh = part.to_mesh()
    verts = np.asarray(mesh.vert_properties); faces = np.asarray(mesh.tri_verts)
    tri = verts[faces]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(b"DC1 mount v3".ljust(80, b" "))
        f.write(np.uint32(len(faces)).tobytes())
        rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        rec["n"] = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
        rec["v"] = tri
        f.write(rec.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description="DC1 转接底座 v3：上薄板+中间凸台+两侧镂空")
    ap.add_argument("--m3-spacing", type=float, default=30.0, help="★实测：相机背面 M3 孔中心距")
    ap.add_argument("--m3-offset-y", type=float, default=0.0)
    ap.add_argument("--nut-af", type=float, default=11.1)
    ap.add_argument("--nut-t", type=float, default=5.6)
    ap.add_argument("--nut-clear", type=float, default=0.3)
    ap.add_argument("--plate-t", type=float, default=2.0, help="上薄板厚度（螺丝穿过这一层）")
    ap.add_argument("--hub-h", type=float, default=None,
                    help="中间凸台高度（默认=螺母厚+0.4）")
    ap.add_argument("--countersink", dest="countersink", action="store_true", default=False,
                    help="M3 用沉头（默认直通孔；薄板用沉头会太薄）")
    ap.add_argument("--no-countersink", dest="countersink", action="store_false")
    ap.add_argument("--hub-d", type=float, default=18.0)
    ap.add_argument("--plate-w", type=float, default=22.0)
    ap.add_argument("--top-recess-d", type=float, default=14.0,
                    help="上板中间凹槽直径（避让 1/4 螺柱）")
    ap.add_argument("--top-recess-depth", type=float, default=2.0,
                    help="上板中间凹槽深度（留底 1mm，螺柱顶不碰相机）")
    ap.add_argument("--stud-clearance", type=float, default=None,
                    help="螺柱可伸出高度=凹槽深度（默认=top_recess_depth）")
    ap.add_argument("--corner-r", type=float, default=3.0)
    ap.add_argument("--m3-d", type=float, default=3.4)
    ap.add_argument("--m3-cs-d", type=float, default=6.4)
    ap.add_argument("--m3-cs-a", type=float, default=90.0)
    ap.add_argument("--stud-d", type=float, default=7.2)
    ap.add_argument("--out", default=str(ROOT / "hardware/out/dc1_mount_v3_draft.stl"))
    args = ap.parse_args()
    args.plate_l = args.m3_spacing + 14.0   # 两端各留 7mm 边

    if args.hub_h is None:
        args.hub_h = args.nut_t + args.nut_clear + 0.4
    if args.hub_h < args.nut_t + args.nut_clear:
        args.hub_h = args.nut_t + args.nut_clear + 0.4
        print(f"[自动] 凸台高度 → {args.hub_h:.1f}mm（要容纳螺母）")

    part = build(args)
    out = Path(args.out)
    write_stl(part, out)
    print(f"STL: {out}")
    verts = np.asarray(part.to_mesh().vert_properties)
    bbox = verts.max(0) - verts.min(0)
    print(f"  尺寸: {bbox[0]:.1f} x {bbox[1]:.1f} x {bbox[2]:.1f} mm")
    print(f"  ★M3 孔距={args.m3_spacing}mm | 上薄板={args.plate_t}mm 凸台={args.hub_h}mm")
    if args.countersink:
        print(f"  螺丝建议: M3x8 沉头（穿过 {args.plate_t}mm 板）")
    else:
        eng = 6 - args.plate_t
        print(f"  螺丝建议: M3x6 盘头/圆头（穿过 {args.plate_t}mm 板，露出约 {eng:.1f}mm 进相机）")
    print(f"  中间凹槽: Ø{args.top_recess_d:g} × {args.top_recess_depth:g}mm 深 → "
          f"1/4 螺柱最多伸到相机面以下 {args.top_recess_depth:g}mm，不会顶到相机")

    # 剖面验证图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = np.linspace(-args.plate_l / 2 - 1, args.plate_l / 2 + 1, 281)
        zs = np.linspace(-0.2, args.hub_h + args.plate_t + 0.2, 120)
        grid = np.array([[x, 6.0, z] for z in zs for x in xs])
        occ = part.to_mesh()
        import trimesh
        m = trimesh.Trimesh(np.asarray(occ.vert_properties), np.asarray(occ.tri_verts))
        g = m.contains(grid).reshape(len(zs), len(xs))
        fig, ax = plt.subplots(figsize=(11, 3.6), dpi=150)
        ax.imshow(g, extent=[xs.min(), xs.max(), zs.min(), zs.max()], origin="lower",
                  cmap="Blues", aspect="auto")
        ax.set_xlabel("X (mm)"); ax.set_ylabel("Z (mm)")
        ax.set_title(f"v3 XZ section (y=6mm, blue=solid): thin top plate, center hub, "
                     f"open sides | M3 spacing {args.m3_spacing:g}mm")
        fig.tight_layout()
        fig.savefig(out.with_name(out.stem + "_section.png"))
        print(f"剖面图: {out.with_name(out.stem + '_section.png')}")
    except Exception as exc:  # noqa: BLE001
        print(f"剖面图失败: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
