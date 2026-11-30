"""目标检测：棋盘（箱底）位姿 + 卫生纸（白色包装物体）分割与顶抓点。

- 棋盘/箱体：整板可见时走 ``findChessboardCornersSB``；被箱体/卫生纸遮挡时用
  「标定会话的基座系棋盘先验 + 当前帧角点精化 + RANSAC PnP」求 ``B_T_G``
  （细节见 :mod:`vision.chessboard`）。箱底即棋盘，故 ``B_T_G`` 同时是放置目标与
  桌面高度来源。
- 卫生纸：绿/白包装 → HSV 颜色分割 + 形态学 + 最大连通域 → ``Detection``；
  深度用于把 mask 中心/最高点转成相机系/基座系 3D，并给出**顶抓点建议**
  （mask 内深度最小 20~30% 像素的中位数位置 = 包装最高处）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from vision import chessboard as cb
from vision.config import VisionConfig, load_config
from vision.geometry import deproject, pixel_to_base, to_base, apply_transform

_PRIOR_CACHE: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}


@dataclass
class Detection:
    """颜色分割目标。mask 为 H×W uint8（0/255），bbox 为 (x,y,w,h)。"""

    name: str
    bbox: tuple[int, int, int, int]
    mask: np.ndarray
    center_px: tuple[float, float]
    area: int
    score: float
    rect: Optional[tuple[tuple[float, float], tuple[float, float], float]] = None  # minAreaRect

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bbox_xywh": [int(v) for v in self.bbox],
            "center_px": [float(self.center_px[0]), float(self.center_px[1])],
            "area": int(self.area),
            "score": float(self.score),
            "rect": None if self.rect is None else [
                [float(self.rect[0][0]), float(self.rect[0][1])],
                [float(self.rect[1][0]), float(self.rect[1][1])], float(self.rect[2])],
        }


@dataclass
class GraspSuggestion:
    """顶抓建议（全部基座系，米）。"""

    target_xyz: tuple[float, float, float]      # 顶抓点（包装最高处）
    center_xyz: tuple[float, float, float]      # mask 中心点的 3D
    center_px: tuple[float, float]
    depth_mm: float                             # 顶抓点处深度（mm）
    yaw_deg: float                              # 物体在桌面的朝向（minAreaRect 长轴）
    height_mm: Optional[float]                  # 相对桌面的高度（有棋盘时）
    rpy_deg: tuple[float, float, float]         # 建议末端 RPY（顶抓）
    score: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_xyz_m": [float(v) for v in self.target_xyz],
            "center_xyz_m": [float(v) for v in self.center_xyz],
            "center_px": [float(self.center_px[0]), float(self.center_px[1])],
            "depth_mm": float(self.depth_mm),
            "yaw_deg": float(self.yaw_deg),
            "height_mm": None if self.height_mm is None else float(self.height_mm),
            "rpy_deg": [float(v) for v in self.rpy_deg],
            "score": float(self.score),
        }


# ---------------------------------------------------------------------- 卫生纸检测
def detect_tissue(bgr: np.ndarray, depth_mm: Optional[np.ndarray] = None,
                  cfg: Optional[VisionConfig] = None) -> Optional[Detection]:
    """HSV 颜色分割检测卫生纸（绿色/白色包装），返回最大连通域 ``Detection``。"""
    cfg = cfg or load_config()
    t = cfg.tissue
    if bgr is None or bgr.ndim != 3:
        raise ValueError("bgr 必须是 H×W×3 的 BGR 图像")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([t.hsv_h_min, t.s_min, t.v_min], dtype=np.uint8)
    upper = np.array([t.hsv_h_max, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    k = max(1, int(t.morph_kernel) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    h, w = mask.shape[:2]
    best = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(best))
    if area < t.min_area_px or area > t.max_area_frac * h * w:
        return None
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [best], -1, 255, thickness=cv2.FILLED)
    # 轻微闭运算修补包装上的白色高光断口
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, kernel)
    M = cv2.moments(filled, binaryImage=True)
    if M["m00"] <= 0:
        return None
    cu, cv_ = M["m10"] / M["m00"], M["m01"] / M["m00"]
    x, y, bw, bh = cv2.boundingRect(best)
    rect = cv2.minAreaRect(best)
    rect_fill = area / max(1.0, float(bw * bh))
    score = 0.5 * min(area / max(1.0, t.min_area_px * 4.0), 1.0) + 0.5 * min(rect_fill / 0.75, 1.0)
    return Detection(name="tissue", bbox=(int(x), int(y), int(bw), int(bh)), mask=filled,
                     center_px=(float(cu), float(cv_)), area=int(area),
                     score=float(np.clip(score, 0.0, 1.0)), rect=rect)


def _window_median_depth(depth_mm: np.ndarray, u: float, v: float, r: int = 2) -> float:
    """在以 (u,v) 为中心的 (2r+1)^2 窗口内取有效深度中位数；无有效值时返回 0。"""
    h, w = depth_mm.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    patch = depth_mm[max(0, vi - r):min(h, vi + r + 1), max(0, ui - r):min(w, ui + r + 1)]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else 0.0


def suggest_top_grasp(
    det: Detection,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    *,
    cfg: Optional[VisionConfig] = None,
    dist: Optional[Sequence[float]] = None,
    table_z_m: Optional[float] = None,
) -> Optional[GraspSuggestion]:
    """由分割 mask + 深度给出顶抓点（基座系）与抓取 RPY 建议；深度无效返回 None。"""
    cfg = cfg or load_config()
    t, g = cfg.tissue, cfg.grasp
    mask = det.mask > 0
    valid = mask & (depth_mm > 0)
    n_mask = int(mask.sum())
    if n_mask == 0 or int(valid.sum()) / n_mask < t.min_valid_depth_frac:
        return None
    ys, xs = np.nonzero(valid)
    zs = depth_mm[ys, xs]
    # 最高处 = 相机系下深度最小（相机斜上视，离相机越近 = 包装顶面越高）
    thr = float(np.percentile(zs, max(1.0, t.top_quantile * 100.0)))
    top_sel = zs <= thr
    if not np.any(top_sel):
        return None
    tu = float(np.median(xs[top_sel]))
    tv = float(np.median(ys[top_sel]))
    tz = _window_median_depth(depth_mm, tu, tv, r=2)
    if tz <= 0:
        tz = float(np.median(zs[top_sel]))
    top_C = deproject(tu, tv, tz, K, dist=dist)
    target = to_base(T_BE, T_EC, top_C)
    # mask 中心 3D
    cu, cv_ = det.center_px
    cz = _window_median_depth(depth_mm, cu, cv_, r=3)
    if cz > 0:
        center = to_base(T_BE, T_EC, deproject(cu, cv_, cz, K, dist=dist))
    else:
        center = target
    # 朝向：minAreaRect 长轴方向（图像系 -> 仅作参考量，单位为度）
    yaw_deg = 0.0
    if det.rect is not None:
        (cx, cy), (rw, rh), ang = det.rect
        yaw_deg = float(ang if rw >= rh else ang + 90.0)
    # 建议 RPY：默认沿用当前末端姿态（顶抓由抓取模块决定），否则用固定值
    if g.use_current_rpy and T_BE is not None:
        from vision.geometry import matrix_to_rpy_deg
        rpy = matrix_to_rpy_deg(np.asarray(T_BE)[:3, :3])
    else:
        rpy = tuple(float(v) for v in g.fixed_rpy_deg)
    height = None
    if table_z_m is not None:
        height = float((target[2] - float(table_z_m)) * 1000.0)
    base = np.array(target, float) + np.array([0.0, 0.0, float(g.z_offset_m)])
    score = float(np.clip(det.score * (0.5 + 0.5 * min(int(valid.sum()) / max(1, n_mask), 1.0)),
                          0.0, 1.0))
    return GraspSuggestion(target_xyz=tuple(float(v) for v in base),
                           center_xyz=tuple(float(v) for v in center),
                           center_px=(float(cu), float(cv_)), depth_mm=float(tz),
                           yaw_deg=yaw_deg, height_mm=height, rpy_deg=tuple(rpy), score=score)


# ---------------------------------------------------------------------- 棋盘/箱体
def _session_prior(cfg: VisionConfig, T_EC: np.ndarray) -> Optional[np.ndarray]:
    """读标定会话反算基座系棋盘先验（带缓存，同一会话只算一次）。"""
    key = str(cfg.board.prior_session)
    if key in _PRIOR_CACHE:
        return _PRIOR_CACHE[key][0]
    try:
        T_B_G, stats = cb.board_pose_from_session(
            key, T_EC, cols=cfg.board.cols, rows=cfg.board.rows, square_m=cfg.board.square_m)
    except (RuntimeError, OSError, KeyError) as exc:
        _PRIOR_CACHE[key] = (None, {"error": str(exc)})  # type: ignore[assignment]
        return None
    _PRIOR_CACHE[key] = (T_B_G, stats)
    return T_B_G


def prior_board_stats(cfg: Optional[VisionConfig] = None) -> dict[str, Any]:
    """先验棋盘的来源统计（供 locate 输出排查）。"""
    cfg = cfg or load_config()
    item = _PRIOR_CACHE.get(str(cfg.board.prior_session))
    if item is None:
        return {"session": str(cfg.board.prior_session), "computed": False}
    return dict(item[1])


def detect_board(
    bgr: np.ndarray,
    depth_mm: Optional[np.ndarray],
    K: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    *,
    cfg: Optional[VisionConfig] = None,
    dist: Optional[Sequence[float]] = None,
    prior_B_TG: Optional[np.ndarray] = None,
) -> Optional[cb.BoardDetection]:
    """检测棋盘/箱底在基座系位姿 ``B_T_G``；整板遮挡时用先验引导，失败返回 None。"""
    cfg = cfg or load_config()
    b = cfg.board
    dist_arr = np.zeros(5) if dist is None else np.asarray(dist, np.float64).reshape(-1)[:5]
    det = cb.detect_full(bgr, cols=b.cols, rows=b.rows, square_m=b.square_m, K=K, dist=dist_arr)
    if det is None and b.use_prior and T_BE is not None:
        prior_B = prior_B_TG if prior_B_TG is not None else _session_prior(cfg, T_EC)
        if prior_B is not None:
            # 多轮迭代：先验 -> 检测 -> 用检测结果当初值再精化（提高近距/先验有偏时的稳健性）
            prior_C = cb.prior_in_camera(prior_B, T_BE, T_EC)
            for _ in range(max(1, int(b.refine_passes))):
                det_try = cb.detect_assisted(
                    bgr, K, dist_arr, prior_C, cols=b.cols, rows=b.rows, square_m=b.square_m,
                    corner_window=b.corner_window, max_shift_px=b.max_shift_px,
                    min_contrast=b.min_contrast, ransac_px=b.ransac_px,
                    min_corners=b.min_corners)
                if det_try is None:
                    break
                det, prior_C = det_try, det_try.T_C_G
    if det is None:
        return None
    det = cb.with_base_pose(det, T_BE, T_EC, cols=b.cols, rows=b.rows, square_m=b.square_m)
    if det.confidence < b.min_score:
        return None
    return det


# ---------------------------------------------------------------- 3D 点云与尺寸估计
def valid_points_base(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    dist: Optional[Sequence[float]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把整幅深度图的有效像素反投影到基座系。

    返回 ``(pts_B (N,3), uv (N,2), depth_mm (N,))``；N 为有效深度像素数。
    含畸变时先 undistortPoints，保证像素->射线的几何正确。
    """
    K = np.asarray(K, np.float64).reshape(3, 3)
    ys, xs = np.nonzero(np.asarray(depth_mm) > 0)
    z = np.asarray(depth_mm, np.float64)[ys, xs]
    uv = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    if uv.shape[0] == 0:  # 深度全无效（相机过近/遮挡），直接返回空
        return np.zeros((0, 3)), np.zeros((0, 2), int), np.zeros((0,))
    if dist is not None:
        import cv2
        norm = cv2.undistortPoints(uv.reshape(-1, 1, 2), K,
                                   np.asarray(dist, np.float64).reshape(-1, 1)).reshape(-1, 2)
    else:
        norm = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]], axis=1)
    pts_C = np.stack([norm[:, 0] * z, norm[:, 1] * z, z], axis=1) / 1000.0
    T_BE = np.asarray(T_BE, np.float64)
    T_EC = np.asarray(T_EC, np.float64)
    R = T_BE[:3, :3] @ T_EC[:3, :3]
    t = T_BE[:3, :3] @ T_EC[:3, 3] + T_BE[:3, 3]
    return pts_C @ R.T + t, uv, z


def estimate_tissue_dims(
    det: Detection,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    table_z_m: Optional[float],
    dist: Optional[Sequence[float]] = None,
) -> Optional[dict[str, Any]]:
    """由 mask + 深度估计卫生纸物理尺寸（毫米）。

    顶视可见面点云在基座系 xy 平面做 PCA 得长/宽（2%~98% 分位抗噪），
    高 = 顶面最高 z - 桌面 z。``min_width_mm`` = min(长,宽)，即夹爪开口需要的最小开度。
    """
    mask = det.mask > 0
    valid = mask & (np.asarray(depth_mm) > 0)
    ys, xs = np.nonzero(valid)
    if xs.size < 50:
        return None
    pts_B, _, _ = valid_points_base(np.where(valid, depth_mm, 0.0), K, T_BE, T_EC, dist)
    xy = pts_B[:, :2]
    center = xy.mean(axis=0)
    cov = np.cov((xy - center).T)
    if not np.all(np.isfinite(cov)) or np.linalg.matrix_rank(cov) < 2:
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)
    axes = eigvecs[:, np.argsort(eigvals)[::-1]]
    proj = (xy - center) @ axes
    lo, hi = np.percentile(proj, [2.0, 98.0], axis=0)
    ext = hi - lo
    length, width = float(max(ext)), float(min(ext))
    top_z = float(np.percentile(pts_B[:, 2], 98.0))
    if table_z_m is not None:
        height = top_z - float(table_z_m)
    else:
        height = float(np.percentile(pts_B[:, 2], 98.0) - np.percentile(pts_B[:, 2], 2.0))
    min_width = min(length, width)
    return {
        "length_mm": round(length * 1000.0, 1),
        "width_mm": round(width * 1000.0, 1),
        "height_mm": round(height * 1000.0, 1),
        "min_width_mm": round(min_width * 1000.0, 1),
        "grippable_by_width": bool(min_width * 1000.0 <= 100.0),
        "gripper_max_open_mm": 100.0,
        "n_points": int(xs.size),
        "top_z_m": round(top_z, 4),
    }


def detect_box_top(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    table_z_m: float,
    *,
    cfg: Optional[VisionConfig] = None,
    dist: Optional[Sequence[float]] = None,
    tissue_mask: Optional[np.ndarray] = None,
) -> Optional[dict[str, Any]]:
    """估计箱体顶部高度（基座系 z，米）。

    做法：有效深度反投影到基座系 → 相对桌面的高度图 → 去掉卫生纸区域与底部夹爪前景 →
    取面积最大的「明显高于桌面」连通域 → 其 z 的 ``top_percentile`` 分位即箱顶高度。
    返回 ``{"box_top_z_m": float, "box_height_mm": float, "area_px": int,
    "bbox_xywh": [...], "mask": HxW uint8}``；找不到返回 None。
    """
    cfg = cfg or load_config()
    b = cfg.box
    pts_B, uv, _ = valid_points_base(depth_mm, K, T_BE, T_EC, dist)
    if pts_B.size == 0:
        return None
    h, w = np.asarray(depth_mm).shape[:2]
    z_map = np.full((h, w), np.nan, np.float64)
    z_map[uv[:, 1].astype(int), uv[:, 0].astype(int)] = pts_B[:, 2]
    height_mm = (z_map - float(table_z_m)) * 1000.0
    with np.errstate(invalid="ignore"):
        cand = (height_mm > b.min_height_mm) & (height_mm < b.max_height_mm)
    cand = np.nan_to_num(cand, nan=False).astype(np.uint8)
    if tissue_mask is not None:
        k = max(1, int(b.tissue_dilate_px) | 1)
        tissue_dil = cv2.dilate((tissue_mask > 0).astype(np.uint8) * 255,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        cand[tissue_dil > 0] = 0
    cand[max(0, h - int(b.exclude_bottom_rows)):, :] = 0  # 底部为腕部夹爪/相机前景
    # 排除贴相机的前景（夹爪通常离相机很近）
    near = np.where(np.asarray(depth_mm) > 0, depth_mm, np.inf) < b.min_mean_depth_mm
    cand[near] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    best_idx, best_area = -1, 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < b.min_area_px:
            continue
        comp = labels == i
        mean_depth = float(np.mean(np.asarray(depth_mm)[comp]))
        if mean_depth < b.min_mean_depth_mm:
            continue
        if area > best_area:
            best_idx, best_area = i, area
    if best_idx < 0:
        return None
    comp = labels == best_idx
    z_vals = z_map[comp]
    z_vals = z_vals[np.isfinite(z_vals)]
    if z_vals.size == 0:
        return None
    box_top_z = float(np.percentile(z_vals, b.top_percentile))
    x, y, bw, bh, _ = (int(v) for v in stats[best_idx])
    return {
        "box_top_z_m": box_top_z,
        "box_height_mm": round((box_top_z - float(table_z_m)) * 1000.0, 1),
        "area_px": int(best_area),
        "bbox_xywh": [x, y, bw, bh],
        "mask": (comp.astype(np.uint8) * 255),
        "score": float(np.clip(best_area / 20000.0, 0.0, 1.0)),
    }


def estimate_table_plane(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    *,
    dist: Optional[Sequence[float]] = None,
    tol_mm: float = 6.0,
    max_points: int = 60000,
    max_iter: int = 6,
) -> Optional[dict[str, Any]]:
    """从深度点云稳健拟合桌面平面（基座系），**不依赖棋盘**。

    棋盘不可见时用它给桌高（``table_z``）兜底：迭代最小二乘拟合 ``z = a·x + b·y + c``，
    每轮剔除残差 > tol 的点；要求残差平面接近水平（|a|,|b| 小）且内点足够多。
    返回 ``{"table_z_m": c, "a":, "b":, "inlier_ratio":, "n_inliers":, "z_std_mm":}``。
    """
    pts_B, _, _ = valid_points_base(depth_mm, K, T_BE, T_EC, dist)
    if pts_B.shape[0] < 200:
        return None
    if pts_B.shape[0] > max_points:
        idx = np.linspace(0, pts_B.shape[0] - 1, max_points).astype(int)
        pts_B = pts_B[idx]
    # 只保留基座系下方合理范围（桌面附近），避免把远处/夹爪当平面
    keep = (pts_B[:, 2] > -0.10) & (pts_B[:, 2] < 0.60) & (np.abs(pts_B[:, 0]) < 2.0) \
        & (np.abs(pts_B[:, 1]) < 2.0)
    pts = pts_B[keep]
    if pts.shape[0] < 200:
        return None
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    # 初值：中位高度 + 水平面
    a, b, c = 0.0, 0.0, float(np.median(z))
    for _ in range(max(1, max_iter)):
        resid = z - (a * x + b * y + c)
        inl = np.abs(resid) < (tol_mm / 1000.0)
        if inl.sum() < 100:
            return None
        A = np.stack([x[inl], y[inl], np.ones(inl.sum())], axis=1)
        coef, *_ = np.linalg.lstsq(A, z[inl], rcond=None)
        a, b, c = (float(v) for v in coef)
    resid = z - (a * x + b * y + c)
    inl = np.abs(resid) < (tol_mm / 1000.0)
    ratio = float(inl.sum() / z.size)
    if ratio < 0.10 or abs(a) > 0.25 or abs(b) > 0.25:
        return None  # 拟合到的不是接近水平的桌面
    return {
        "table_z_m": c,
        "a": a,
        "b": b,
        "inlier_ratio": ratio,
        "n_inliers": int(inl.sum()),
        "z_std_mm": round(float(np.std(resid[inl])) * 1000.0, 2),
    }
