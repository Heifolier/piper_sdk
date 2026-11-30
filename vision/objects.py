"""现场目标检测：灰黑色泡沫方块（可抓取目标）+ 棕色纸箱（目标容器）。

相对 `vision/targets.py`（棋盘/卫生纸）的补充模块，供 `vision/pipeline.locate_scene`
在「棋盘翻面、目标物换成泡沫方块」的最终场景下使用。

两个检测都建立在同一份「深度图 -> 基座系点云」之上（:class:`BaseMap`，只反投影一次）：
- 方块：HSV 低饱和中低亮度 + 深度高度门（顶面高于桌面 12~180mm）+ 形态学 + 连通域评分；
  顶面点云 PCA 得长/宽/高，短边即夹爪开口最小需求；顶抓点取顶面中心。
- 纸箱：HSV 棕色 + 最大连通域 -> 箱体点云；箱沿（距箱顶 15mm 内）点云在基座系 xy 求
  最小外接矩形 -> 箱口中心/内口范围；箱壁顶 = 箱体点云 z 的 98 分位。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from vision.config import VisionConfig, load_config
from vision.geometry import invert_transform, to_base


@dataclass
class BaseMap:
    """一次反投影的结果：有效深度像素的基座系坐标 + 稀疏 z 图（无效=nan）。"""

    pts_B: np.ndarray       # (N,3) 基座系点，米
    uv: np.ndarray          # (N,2) 对应像素坐标（int）
    z_map: np.ndarray       # (H,W) 基座系 z，无效=nan
    valid: np.ndarray       # (H,W) bool，深度>0
    depth: np.ndarray       # (H,W) 深度 mm
    K: np.ndarray           # 3x3 彩色内参
    dist: Optional[np.ndarray]  # 畸变系数 (5,)，可空
    T_BE: np.ndarray        # 4x4 末端->基座
    T_EC: np.ndarray        # 4x4 相机->末端

    def points_in_mask(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """取 mask 内有效深度像素的基座点与像素坐标。"""
        on = mask[self.uv[:, 1], self.uv[:, 0]] > 0
        return self.pts_B[on], self.uv[on]

    def deproject_uv(self, u: float, v: float, depth_mm: float) -> np.ndarray:
        """像素 + 深度 -> 基座系点（米），含去畸变。"""
        from vision.geometry import deproject
        return to_base(self.T_BE, self.T_EC, deproject(u, v, depth_mm, self.K, dist=self.dist))


def build_base_map(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    dist: Optional[Sequence[float]] = None,
) -> BaseMap:
    """深度图 -> 基座系点云（含去畸变），供所有 3D 检测复用。"""
    depth = np.asarray(depth_mm, np.float32)
    K = np.asarray(K, np.float64).reshape(3, 3)
    ys, xs = np.nonzero(depth > 0)
    z = depth[ys, xs].astype(np.float64)
    uv = np.stack([xs, ys], axis=1)
    if uv.shape[0] == 0:  # 深度全无效：返回空点云（上层按「无目标」处理）
        z_map = np.full(depth.shape, np.nan, np.float64)
        return BaseMap(pts_B=np.zeros((0, 3)), uv=np.zeros((0, 2), int), z_map=z_map,
                       valid=depth > 0, depth=depth, K=K,
                       dist=None if dist is None else np.asarray(dist, np.float64).reshape(-1),
                       T_BE=np.asarray(T_BE, np.float64), T_EC=np.asarray(T_EC, np.float64))
    if dist is not None:
        norm = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), K,
                                   np.asarray(dist, np.float64).reshape(-1, 1)).reshape(-1, 2)
    else:
        norm = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]], axis=1)
    pts_C = np.stack([norm[:, 0] * z, norm[:, 1] * z, z], axis=1) / 1000.0
    T_BE = np.asarray(T_BE, np.float64)
    T_EC = np.asarray(T_EC, np.float64)
    R = T_BE[:3, :3] @ T_EC[:3, :3]
    t = T_BE[:3, :3] @ T_EC[:3, 3] + T_BE[:3, 3]
    pts_B = pts_C @ R.T + t
    z_map = np.full(depth.shape, np.nan, np.float64)
    z_map[ys, xs] = pts_B[:, 2]
    return BaseMap(pts_B=pts_B, uv=uv, z_map=z_map, valid=depth > 0, depth=depth,
                   K=K, dist=None if dist is None else np.asarray(dist, np.float64).reshape(-1),
                   T_BE=T_BE, T_EC=T_EC)


def _pca_xy_dims(pts_B: np.ndarray) -> tuple[float, float, np.ndarray]:
    """基座系 xy 平面 PCA 尺寸：返回 (长, 宽, 中心)。2%~98% 分位抗噪。"""
    xy = np.asarray(pts_B)[:, :2]
    center = xy.mean(axis=0)
    if xy.shape[0] < 10:
        return 0.0, 0.0, center
    cov = np.cov((xy - center).T)
    if not np.all(np.isfinite(cov)) or np.linalg.matrix_rank(cov) < 2:
        return 0.0, 0.0, center
    eigvals, eigvecs = np.linalg.eigh(cov)
    axes = eigvecs[:, np.argsort(eigvals)[::-1]]
    proj = (xy - center) @ axes
    lo, hi = np.percentile(proj, [2.0, 98.0], axis=0)
    ext = hi - lo
    # 用投影中心回算基座系中心（比原均值更稳）
    center = center + axes @ ((lo + hi) / 2.0 - 0.0) * 0.0  # 保持均值中心，避免过拟合
    return float(max(ext)), float(min(ext)), center


def detect_foam_block(
    bgr: np.ndarray,
    base: BaseMap,
    table_z_m: float,
    cfg: Optional[VisionConfig] = None,
    *,
    box_mask: Optional[np.ndarray] = None,
) -> Optional[dict[str, Any]]:
    """检测灰黑色泡沫方块（颜色定形状、深度定高度/3D），返回顶抓点与尺寸估计。

    深色泡棉对结构光吸收强，顶面深度常有空洞：因此**形状/尺寸来自彩色 mask**（minAreaRect
    的像素尺寸 × 深度 / fx 近似），高度来自有效深度点的 base z 上分位，顶抓点优先用顶面
    有效深度像素，其次用 mask 顶部中心像素的窗口中位深度。失败返回 None。

    返回键：``top_xyz_m``、``center_xyz_m``、``center_px``、``bbox_xywh``、``size_mm``（长,宽,高）、
    ``min_width_mm``、``height_mm``、``score``、``mask``、``depth_valid_frac``。
    """
    cfg = cfg or load_config()
    o = cfg.object
    if bgr is None or base is None:
        return None
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    mask = ((s <= o.s_max) & (v >= o.v_min) & (v <= o.v_max)).astype(np.uint8) * 255
    k = max(1, int(o.morph_kernel) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # 排除桌面级像素（阴影/桌面污渍）：深度有效且 base z 与桌面差 < 6mm
    with np.errstate(invalid="ignore"):
        h_mm = (base.z_map - float(table_z_m)) * 1000.0
    table_like = np.isfinite(base.z_map) & (np.abs(np.nan_to_num(h_mm, nan=1e9)) < 6.0)
    mask[table_like] = 0
    mask[max(0, h - int(o.exclude_bottom_rows)):, :] = 0  # 腕部夹爪前景
    near = np.where(base.depth > 0, base.depth, np.inf) < o.min_mean_depth_mm
    mask[near] = 0
    if box_mask is not None:  # 目标在箱外桌面：排除纸箱区域
        dil = cv2.dilate((box_mask > 0).astype(np.uint8) * 255,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                   (max(1, o.box_exclude_dilate_px) | 1,) * 2))
        mask[dil > 0] = 0
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best: Optional[dict[str, Any]] = None
    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < o.min_area_px or area > o.max_area_frac * w * h:
            continue
        x, y, bw, bh = (int(vv) for vv in stats[i, :4])
        if y + bh >= h - 2:  # 触底 -> 夹爪/前景
            continue
        comp = labels == i
        cu, cv = np.nonzero(comp)
        rect = cv2.minAreaRect(np.stack([cu, cv], axis=1).astype(np.int32))
        rw, rh = float(rect[1][0]), float(rect[1][1])
        if min(rw, rh) < 12:
            continue
        if max(rw, rh) / max(1e-6, min(rw, rh)) > o.max_aspect:
            continue
        rect_fill = area / max(1.0, rw * rh)
        if rect_fill < 0.35:
            continue
        # 该连通域内有效深度点（用于高度/3D）
        pts_valid, uv_valid = base.points_in_mask(comp)
        valid_frac = float(pts_valid.shape[0]) / max(1, area)
        if pts_valid.shape[0] < 40 or valid_frac < 0.10:
            continue
        z_vals = pts_valid[:, 2]
        top_z = float(np.percentile(z_vals, 97))
        height_mm = (top_z - float(table_z_m)) * 1000.0
        if height_mm < o.min_height_mm or height_mm > o.max_height_mm:
            continue
        # 顶面 3D 点（距最高点 10mm 内）；不足则退化为最靠近相机的 20 个点
        top_sel = z_vals >= top_z - 0.010
        if int(top_sel.sum()) < 15:
            order = np.argsort(-z_vals)
            top_sel = np.zeros_like(top_sel)
            top_sel[order[:20]] = True
        top_pts = pts_valid[top_sel]
        top_uv = uv_valid[top_sel]
        top_x, top_y = float(np.median(top_pts[:, 0])), float(np.median(top_pts[:, 1]))
        # 顶抓点像素 = 顶面有效点的中位像素；若顶面点偏一侧则用连接域质心
        tu = float(np.median(top_uv[:, 0]))
        tv = float(np.median(top_uv[:, 1]))
        tz_mm = float(np.median(base.depth[top_uv[:, 1], top_uv[:, 0]]))
        top_C = base.deproject_uv(tu, tv, tz_mm)
        top_C = np.array([top_x, top_y, top_z])  # 用顶面点云统计更稳（去畸变一致）
        # 尺寸：优先用「顶面点集」的像素 minAreaRect（可排除与方块相连的夹爪/阴影），
        # 顶面点不足时退回整个连通域；像素尺寸 × 中位深度 / fx 近似毫米
        fx = float(base.K[0, 0])
        med_depth_m = float(np.median(base.depth[top_uv[:, 1], top_uv[:, 0]])) / 1000.0
        if top_uv.shape[0] >= 15:
            top_rect = cv2.minAreaRect(top_uv.astype(np.int32))
            trw, trh = float(top_rect[1][0]), float(top_rect[1][1])
            if trw >= 8 and trh >= 8:
                rw, rh = trw, trh
        size_l = max(rw, rh) * med_depth_m / fx * 1000.0
        size_w = min(rw, rh) * med_depth_m / fx * 1000.0
        size = (round(size_l, 1), round(size_w, 1), round(height_mm, 1))
        # 中心：顶面点的 xy 中位 + 顶面 z
        center_xyz = np.array([top_x, top_y, top_z])
        score = float(np.clip(0.45 * min(area / (o.min_area_px * 4.0), 1.0)
                              + 0.35 * min(rect_fill / 0.7, 1.0)
                              + 0.20 * min(valid_frac / 0.5, 1.0), 0.0, 1.0))
        cand = {"top_xyz_m": tuple(float(q) for q in top_C),
                "center_xyz_m": tuple(float(q) for q in center_xyz),
                "center_px": (tu, tv),
                "bbox_xywh": (x, y, bw, bh),
                "size_mm": size,
                "min_width_mm": float(min(size[0], size[1])),
                "height_mm": float(size[2]),
                "depth_valid_frac": valid_frac,
                "score": score, "mask": comp.astype(np.uint8) * 255}
        if best is None or cand["score"] > best["score"]:
            best = cand
    return best


def detect_box_target(
    bgr: np.ndarray,
    base: BaseMap,
    table_z_m: float,
    cfg: Optional[VisionConfig] = None,
) -> Optional[dict[str, Any]]:
    """检测棕色纸箱：箱口中心/箱沿高度/内口范围。返回字典，失败返回 None。

    返回键：``center_xyz_m``（箱口中心，基座系米）、``top_z_m``、``inner_xywh_m``
    （x_min,y_min,w,h，基座系米）、``score``、``mask``、``box_height_mm``、``truncated``。
    """
    cfg = cfg or load_config()
    b = cfg.box_target
    if bgr is None or base is None:
        return None
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (b.h_min, b.s_min, b.v_min), (b.h_max, 255, b.v_max))
    k = max(1, int(b.morph_kernel) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    big = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(big))
    if area < b.min_area_px:
        return None
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [big], -1, 255, thickness=cv2.FILLED)
    x, y, bw, bh = cv2.boundingRect(big)
    truncated = bool(x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1)
    pts, uv = base.points_in_mask(filled)
    if pts.shape[0] < 50:
        return None
    z_vals = pts[:, 2]
    top_z = float(np.percentile(z_vals, 98))
    if (top_z - float(table_z_m)) * 1000.0 < b.min_height_mm:
        return None  # 看不到箱沿/箱壁（只看到箱体下部或颜色误检）-> 不返回假箱口
    # 箱沿（距箱顶 top_band 内的点）-> 基座系 xy 最小外接矩形
    rim = pts[:, 2] >= top_z - b.top_band_mm / 1000.0
    rim_xy = pts[rim, :2]
    if rim_xy.shape[0] < 10:
        rim_xy = pts[:, :2]
    rect = cv2.minAreaRect(rim_xy.astype(np.float32).reshape(-1, 1, 2))
    (cx, cy), (rw, rh), ang = rect
    if truncated or min(rw, rh) < 0.03:
        # 箱体被图像边缘截断 / 低视角只看到近端箱沿：用「箱沿线段 + 假设箱深」估箱口中心。
        # 方向 = 从相机指向箱沿（远离相机的一侧就是箱内）。
        rc = rim_xy.mean(axis=0)
        cov = np.cov((rim_xy - rc).T)
        ax = np.linalg.eigh(cov)[1][:, -1] if np.all(np.isfinite(cov)) else np.array([1.0, 0.0])
        ext = np.percentile((rim_xy - rc) @ ax, [2, 98])
        rim_len = float(ext[1] - ext[0])
        cam_xy = (np.asarray(base.T_BE) @ np.asarray(base.T_EC))[:2, 3]
        away = rc - cam_xy
        if np.linalg.norm(away) < 1e-3:
            away = ax
        away = away / np.linalg.norm(away)
        assumed = float(b.assumed_depth_m)
        mouth_xy = rc + away * (assumed / 2.0)  # 从近端箱沿往箱内推半个箱深
        cx, cy = float(mouth_xy[0]), float(mouth_xy[1])
        inner_w = max(0.0, rim_len - 2.0 * b.wall_thickness_mm / 1000.0)
        inner_h = max(0.0, assumed - 2.0 * b.wall_thickness_mm / 1000.0)
        ang = 0.0
        truncated = True
    else:
        inner_w = max(0.0, rw - 2.0 * b.wall_thickness_mm / 1000.0)
        inner_h = max(0.0, rh - 2.0 * b.wall_thickness_mm / 1000.0)
    # 内口范围（轴对齐近似，基座系米）
    inner_xywh = (float(cx - inner_w / 2.0), float(cy - inner_h / 2.0), float(inner_w),
                  float(inner_h))
    center = np.array([cx, cy, top_z])
    score = float(np.clip(0.6 * min(area / (b.min_area_px * 3.0), 1.0)
                          + 0.4 * (0.0 if truncated else 1.0), 0.0, 1.0))
    return {
        "center_xyz_m": tuple(float(v) for v in center),
        "top_z_m": top_z,
        "inner_xywh_m": inner_xywh,
        "box_height_mm": round((top_z - float(table_z_m)) * 1000.0, 1),
        "area_px": int(area),
        "bbox_xywh": (x, y, bw, bh),
        "truncated": truncated,
        "score": score,
        "mask": filled,
    }
