// =============================================================================
// Orbbec DaBai DC1 相机 → 1/4-20 UNC 桌面支架 转接底座（参数化）
//
// 连接关系：相机背面 2×M3 ← M3 沉头螺丝 ← 本转接件 ← 1/4-20 六角螺母 ← 支架螺柱
//
// 用法：把下面【需要实测】的 5 个参数改成你的实测值，导出 STL 即可。
// 打印方向：底面（螺母槽所在面）朝下，放在打印平台上。
// 依赖：OpenSCAD 2021+；导出 STL 用 F6 渲染后 File → Export → STL。
// =============================================================================

/* ===================== 需要实测（务必改成实测值） ===================== */
m3_spacing   = 30.0;   // 相机背面两个 M3 孔的中心距（mm）—— 必测
m3_offset_y  = 0.0;    // 两孔中心相对相机背面中心的上下偏移（mm，通常 0）
nut_af       = 11.1;   // 1/4-20 六角螺母“对边宽”AF（mm，标准 7/16" = 11.11）
nut_t        = 5.6;    // 螺母厚度（mm，标准 1/4-20 六角螺母约 5.5~5.6）
// 注：螺丝旋入相机的最大深度请实测；本模型按 M3×6 沉头螺丝设计（露出约 4.2mm）

/* ===================== 可按打印/装配微调 ===================== */
plate_l = 46;          // 转接板长度（沿两孔连线方向，mm）
plate_w = 20;          // 转接板宽度（mm）
plate_t = 5;           // 转接板厚度（mm）
corner_r = 3;          // 圆角半径（mm）

m3_d     = 3.4;        // M3 通孔（含装配间隙）
m3_cs_d  = 6.4;        // M3 沉头最大直径（M3 沉头螺钉头约 5.6~6.0，留余量）
m3_cs_a  = 90;         // 沉头角度（沉头螺钉标准 90°）

boss_d   = 17;         // 螺母凸台直径（mm）—— 若与 M3 沉头孔重叠，改小或加大 m3_spacing
boss_h   = 7;          // 凸台高度（mm）—— 决定相机与支架板之间的距离
stud_d   = 7.2;        // 1/4 螺柱穿过凸台的过孔（mm）
nut_depth_clear = 0.3; // 螺母槽深度余量

$fn = 64;

// -----------------------------------------------------------------------------
module rounded_plate() {
    hull() {
        for (x = [-plate_l/2 + corner_r, plate_l/2 - corner_r])
            for (y = [-plate_w/2 + corner_r, plate_w/2 - corner_r])
                translate([x, y, 0]) cylinder(r = corner_r, h = plate_t);
    }
}

module hex_nut_pocket() {
    // 六角螺母对边宽 AF → 外接圆半径 = AF / (2*cos(30°))
    r_hex = nut_af / (2 * cos(30));
    cylinder(r = r_hex, h = nut_t + nut_depth_clear, $fn = 6);
}

// 底部沉头孔：从 z=0（底面）向下开口的锥孔 + 通孔
module m3_countersunk(x, y) {
    translate([x, y, -0.01]) {
        // 90° 沉头锥：顶径 m3_cs_d，锥深 = (m3_cs_d - m3_d)/2
        cylinder(r1 = m3_cs_d/2, r2 = m3_d/2,
                 h = (m3_cs_d - m3_d) / 2 / tan(m3_cs_a/2) + 0.01);
        // 通孔
        translate([0, 0, (m3_cs_d - m3_d) / 2 / tan(m3_cs_a/2)])
            cylinder(d = m3_d, h = plate_t + 1);
    }
}

module dc1_mount() {
    difference() {
        union() {
            rounded_plate();
            // 底部螺母凸台
            translate([0, 0, -boss_h]) cylinder(d = boss_d, h = boss_h + 0.01);
        }
        // 两个 M3 沉头孔（按实测孔距）
        for (sx = [-1, 1])
            m3_countersunk(sx * m3_spacing/2, m3_offset_y);
        // 螺母槽（从底面向上）
        translate([0, 0, -boss_h - 0.01]) hex_nut_pocket();
        // 1/4 螺柱过孔（从底面贯通到板上表面）
        translate([0, 0, -boss_h - 0.01]) cylinder(d = stud_d, h = boss_h + plate_t + 2);
        // 螺母槽顶部 45° 倒角（便于打印，免支撑）
        translate([0, 0, nut_t + nut_depth_clear - boss_h])
            cylinder(r1 = nut_af/2/cos(30) + 1.2, r2 = nut_af/2/cos(30), h = 1.2, $fn = 6);
    }
}

dc1_mount();
