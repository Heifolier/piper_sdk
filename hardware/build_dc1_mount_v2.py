#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DC1 → 1/4-20 支架 转接底座 v2（两侧凸起、中间凹陷）

布局（从相机侧看）：
    ┌──────────────────────────────┐
    │  [凸台+M3沉孔]   凹槽+螺帽   [凸台+M3沉孔] │   ← 相机压在两个凸台上
    └──────────────────────────────┘
    中间凹槽里嵌 1/4-20 金属六角螺母，底面薄皮让支架螺柱穿入。

关键点：
* 中间**不打印螺纹**，用标准 1/4-20 六角螺母（对边 11.1mm）嵌入
* 凸台比螺帽顶面高 1~2mm，相机不会碰到螺帽
* 底部薄皮（默认 2.5mm）+ 螺母 5.6mm → 支架螺柱需 ≥ 8~10mm 长
* M3 孔为 Ø3.4 通孔 + 底面 90° 沉头（沉头螺丝从底面穿入相机）

用法：
    python3 hardware/build_dc1_mount_v2.py --m3-spacing 32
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
    corners = [Manifold.cylinder(p.height, r, r, 48, True).translate([x, y, p.height / 2])
               for x in (-hx, hx) for y in (-hy, hy)]
    part = Manifold.batch_hull(corners)

    # 中间凹槽（从顶面往下，保留底部薄皮 mid_floor）
    recess_depth = p.height - p.mid_floor
    recess = Manifold.cube([p.recess_w, p.plate_w - 2 * p.wall, recess_depth], True).translate(
        [0, 0, p.mid_floor + recess_depth / 2])
    part = part - recess

    # 1/4-20 六角螺母槽（槽底在 mid_floor，向上）
    r_hex = p.nut_af / (2 * np.cos(np.radians(30)))
    nut_h = p.nut_t + p.nut_clear
    if p.nut_af > p.recess_w - 0.5 or p.nut_af > (p.plate_w - 2 * p.wall) - 0.3:
        raise ValueError(
            f"螺母{ p.nut_af }mm 放不下：需加大 plate_w 或 recess_w")
    nut = Manifold.cylinder(nut_h, r_hex, r_hex, 6, True).translate(
        [0, 0, p.mid_floor + nut_h / 2])
    part = part - nut
    # 螺母槽顶部 45° 倒角（便于放螺母）
    part = part - Manifold.cylinder(1.0, r_hex + 0.8, r_hex, 6, True).translate(
        [0, 0, p.mid_floor + nut_h - 0.5])

    # 支架螺柱过孔（穿过底部薄皮）
    part = part - Manifold.cylinder(p.mid_floor + 0.5, p.stud_d / 2, p.stud_d / 2, 64, True).translate(
        [0, 0, (p.mid_floor + 0.5) / 2])

    # 两侧凸台上的 M3 通孔 + 底面 90° 沉头
    cs_h = (p.m3_cs_d - p.m3_d) / 2 / np.tan(np.radians(p.m3_cs_a / 2))
    for sx in (-1, 1):
        x, y = sx * p.m3_spacing / 2, p.m3_offset_y
        part = part - Manifold.cylinder(cs_h, p.m3_d / 2, p.m3_cs_d / 2, 64, True).translate(
            [x, y, cs_h / 2])
        part = part - Manifold.cylinder(p.height + 1, p.m3_d / 2, p.m3_d / 2, 64, True).translate(
            [x, y, (p.height + 1) / 2])

    # 外缘 1mm 倒角（顶面）
    cham = []
    for sx in (-1, 1):
        cham.append(Manifold.cube([1.0, p.plate_w + 2, 1.0], True).rotate([0, 45, 0]).translate(
            [sx * (p.plate_l / 2), 0, p.height]))
    for c in cham:
        part = part - c
    return part


def write_stl(part: Manifold, out: Path) -> None:
    mesh = part.to_mesh()
    verts = np.asarray(mesh.vert_properties); faces = np.asarray(mesh.tri_verts)
    tri = verts[faces]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(b"DC1 mount v2".ljust(80, b" "))
        f.write(np.uint32(len(faces)).tobytes())
        rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        rec["n"] = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
        rec["v"] = tri
        f.write(rec.tobytes())


def render(part: Manifold, png: Path, title: str, elev: float, azim: float) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        mesh = part.to_mesh()
        verts = np.asarray(mesh.vert_properties); faces = np.asarray(mesh.tri_verts)
        tri = verts[faces]
        fig = plt.figure(figsize=(10, 7), dpi=150)
        ax = fig.add_subplot(111, projection="3d")
        ax.add_collection3d(Poly3DCollection(tri, facecolor="#8fb3d9",
                                             edgecolor="#33465c", linewidth=0.08))
        lo, hi = verts.min(0), verts.max(0); ctr = (lo + hi) / 2; rad = max(hi - lo) * 0.6
        ax.set_xlim(ctr[0] - rad, ctr[0] + rad)
        ax.set_ylim(ctr[1] - rad, ctr[1] + rad)
        ax.set_zlim(ctr[2] - rad, ctr[2] + rad)
        ax.set_box_aspect([1, 1, 1]); ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
        ax.set_title(title)
        fig.tight_layout(); fig.savefig(png)
        print(f"预览图: {png}")
    except Exception as exc:  # noqa: BLE001
        print(f"预览图失败: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description="DC1 转接底座 v2（两侧凸起、中间凹陷）")
    ap.add_argument("--m3-spacing", type=float, default=30.0, help="★实测：相机背面 M3 孔中心距")
    ap.add_argument("--m3-offset-y", type=float, default=0.0, help="★实测：两孔上下偏移")
    ap.add_argument("--nut-af", type=float, default=11.1, help="1/4-20 六角螺母对边宽")
    ap.add_argument("--nut-t", type=float, default=5.6, help="螺母厚度")
    ap.add_argument("--nut-clear", type=float, default=0.3)
    ap.add_argument("--height", type=float, default=9.0, help="总高（相机安装面到支架面）")
    ap.add_argument("--mid-floor", type=float, default=2.5, help="底部薄皮厚度（螺柱穿过）")
    ap.add_argument("--plate-w", type=float, default=22.0)
    ap.add_argument("--recess-w", type=float, default=15.0, help="中间凹槽宽")
    ap.add_argument("--wall", type=float, default=2.5, help="凹槽两侧壁厚")
    ap.add_argument("--pad-l", type=float, default=14.0, help="两侧凸台长度")
    ap.add_argument("--corner-r", type=float, default=3.0)
    ap.add_argument("--m3-d", type=float, default=3.4)
    ap.add_argument("--m3-cs-d", type=float, default=6.4)
    ap.add_argument("--m3-cs-a", type=float, default=90.0)
    ap.add_argument("--stud-d", type=float, default=7.2)
    ap.add_argument("--out", default=str(ROOT / "hardware/out/dc1_mount_v2_draft.stl"))
    args = ap.parse_args()
    args.plate_l = args.m3_spacing + args.pad_l + 6.0  # 两端各留 3mm 边

    need = args.nut_af + 2 * args.wall + 0.3
    if args.recess_w < need:
        print(f"[自动] 凹槽宽 {args.recess_w} → {need:.1f} mm（放得下螺母）")
        args.recess_w = need

    part = build(args)
    out = Path(args.out)
    write_stl(part, out)
    verts = np.asarray(part.to_mesh().vert_properties)
    bbox = verts.max(0) - verts.min(0)
    print(f"STL: {out}")
    print(f"  尺寸: {bbox[0]:.1f} x {bbox[1]:.1f} x {bbox[2]:.1f} mm")
    print(f"  ★M3 孔距={args.m3_spacing}mm 螺母={args.nut_af}/{args.nut_t}mm "
          f"总高={args.height}mm 底皮={args.mid_floor}mm")
    print(f"  提示：支架 1/4 螺柱长度需 ≥ {args.mid_floor + args.nut_t + 1:.0f}mm")
    render(part, out.with_name(out.stem + "_top.png"),
           f"v2 top: pads + recessed nut pocket (M3 {args.m3_spacing:g}mm)", 30, -55)
    render(part, out.with_name(out.stem + "_bottom.png"),
           "v2 bottom: M3 countersinks + stud hole", -30, -55)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
