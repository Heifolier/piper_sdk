"""单帧质量评估：棋盘角点检测、清晰度、板面位姿/距离、图像覆盖、相似度签名。

供 keyframe_selector（离线筛选）和 collect.py（手动保存关键帧）共用。
角点顺序严格遵循 `cv2.findChessboardCornersSB` 输出（行优先），与 solvePnP 的
objectPoints 一一对应。
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

if TYPE_CHECKING:
    from drivers.orbbec_camera import CameraIntrinsics

BOARD_COLS = 10
BOARD_ROWS = 7
SQUARE_M = 0.030
_REQUIRED = BOARD_COLS * BOARD_ROWS


# ---------------------------------------------------------------------------
# 角点
# ---------------------------------------------------------------------------
def detect_corners(bgr: np.ndarray, size: tuple[int, int] = (BOARD_COLS, BOARD_ROWS),
                   use_fallback: bool = True) -> tuple[bool, np.ndarray | None, dict]:
    """优先 findChessboardCornersSB，失败时回退经典法；返回 (ok, corners[N,2], meta)。"""
    gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    flags = 0
    if hasattr(cv2, "CALIB_CB_EXHAUSTIVE"):
        flags |= cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, size, flags=flags)
    method = "SB"
    if not ok and use_fallback:
        ok, corners = cv2.findChessboardCorners(
            gray, size, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        method = "classic"
        if ok and corners is not None:
            corners = cv2.cornerSubPix(
                gray, corners, (5, 5), (-1, -1),
                criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    if not ok or corners is None:
        return False, None, {"method": method, "n": 0}
    points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    return True, points, {"method": method, "n": int(points.shape[0])}


def object_points(size: tuple[int, int] = (BOARD_COLS, BOARD_ROWS),
                  square_m: float = SQUARE_M) -> np.ndarray:
    """棋盘角点三维坐标（板坐标系，行优先，单位米）。"""
    cols, rows = size
    pts = np.zeros((cols * rows, 3), dtype=np.float32)
    for row in range(rows):
        for col in range(cols):
            pts[row * cols + col] = (col * square_m, row * square_m, 0.0)
    return pts


def grid_indices(size: tuple[int, int] = (BOARD_COLS, BOARD_ROWS)) -> list[list[int]]:
    """每个角点对应的 (列, 行) 网格索引，顺序与 object_points 一致。"""
    cols, rows = size
    return [[col, row] for row in range(rows) for col in range(cols)]


# ---------------------------------------------------------------------------
# 清晰度
# ---------------------------------------------------------------------------
def sharpness(bgr: np.ndarray, corners: np.ndarray | None = None, margin: float = 0.25) -> float:
    """Laplacian 方差（清晰度），优先在棋盘 ROI 内统计，避免背景干扰。"""
    gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if corners is not None and len(corners) >= 3:
        pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        x0, y0 = np.floor(pts.min(axis=0)).astype(int)
        x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
        dx = int((x1 - x0) * margin) + 2
        dy = int((y1 - y0) * margin) + 2
        height, width = gray.shape[:2]
        x0, y0 = max(0, x0 - dx), max(0, y0 - dy)
        x1, y1 = min(width, x1 + dx), min(height, y1 + dy)
        if x1 - x0 > 10 and y1 - y0 > 10:
            gray = gray[y0:y1, x0:x1]
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ---------------------------------------------------------------------------
# 板面位姿 / 距离
# ---------------------------------------------------------------------------
def _intr_arrays(intr: "CameraIntrinsics") -> tuple[np.ndarray, np.ndarray]:
    mat = np.array([[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
                   dtype=np.float64)
    dist = np.array([[getattr(intr, "k1", 0.0), getattr(intr, "k2", 0.0),
                      getattr(intr, "p1", 0.0), getattr(intr, "p2", 0.0),
                      getattr(intr, "k3", 0.0)]], dtype=np.float64)
    return mat, dist


def board_pose(corners: np.ndarray, intr: "CameraIntrinsics",
               size: tuple[int, int] = (BOARD_COLS, BOARD_ROWS),
               square_m: float = SQUARE_M) -> tuple[bool, dict]:
    """solvePnP 求棋盘相对相机的位姿；返回 (ok, {"rvec","tvec","distance_mm"})。"""
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != size[0] * size[1]:
        return False, {}
    mat, dist = _intr_arrays(intr)
    # 有畸变时先做去畸变，避免 PnP 距离被边缘畸变带偏
    if float(np.max(np.abs(dist))) > 1e-9:
        pts = cv2.undistortPoints(pts.reshape(-1, 1, 2), mat, dist, P=mat).reshape(-1, 2)
    obj = object_points(size, square_m)
    method = cv2.SOLVEPNP_IPPE if hasattr(cv2, "SOLVEPNP_IPPE") else cv2.SOLVEPNP_ITERATIVE
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, pts, mat, np.zeros(5), flags=method)
    except cv2.error:
        return False, {}
    if not ok:
        return False, {}
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(3)
    return True, {
        "rvec": rvec,
        "tvec": tvec,
        "distance_mm": float(np.linalg.norm(tvec) * 1000.0),
    }


def board_distance_mm(corners: np.ndarray, intr: "CameraIntrinsics | None",
                      size: tuple[int, int] = (BOARD_COLS, BOARD_ROWS),
                      square_m: float = SQUARE_M) -> float | None:
    """棋盘到相机距离（mm）；无内参时用“等效视场”兜底估计。"""
    if intr is not None:
        ok, pose = board_pose(corners, intr, size, square_m)
        if ok:
            return float(pose["distance_mm"])
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] < 4:
        return None
    width_span = float(np.ptp(pts[:, 0]))
    height_span = float(np.ptp(pts[:, 1]))
    # 以棋盘物理尺寸和像素跨度反推距离量级（仅作多样性参考，非精确值）
    physical = max(float(size[0] - 1) * square_m, float(size[1] - 1) * square_m)
    span = max(width_span, height_span, 1.0)
    return float(physical / span * 600.0 * 1000.0)


# ---------------------------------------------------------------------------
# 图像覆盖 / 相似度
# ---------------------------------------------------------------------------
def coverage_cell(corners: np.ndarray, frame_shape: tuple[int, ...],
                  grid: int = 3) -> int:
    """棋盘中心落在 grid×grid 画面分区中的序号。"""
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    center = pts.mean(axis=0)
    height, width = frame_shape[:2]
    col = int(np.clip(center[0] / max(width, 1) * grid, 0, grid - 1))
    row = int(np.clip(center[1] / max(height, 1) * grid, 0, grid - 1))
    return row * grid + col


def image_signature(bgr: np.ndarray, size: tuple[int, int] = (48, 36)) -> np.ndarray:
    """低分辨率归一化灰度签名，用于相似度去重（点积即相关系数）。"""
    gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= float(small.mean())
    norm = float(np.linalg.norm(small))
    if norm < 1e-6:
        return small.reshape(-1)
    return (small / norm).reshape(-1)


def signature_similarity(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """两个图像签名的相关系数（约 [-1,1]，1 表示几乎相同）。"""
    return float(np.dot(sig_a, sig_b))


# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
def resolve_image_path(session_dir: str | Path, filename: str) -> Path:
    """把 rgb_index.csv 的 filename 解析为真实路径（兼容绝对/相对/仅基名）。"""
    session = Path(session_dir)
    path = Path(filename)
    if path.is_absolute():
        return path
    candidates = [session / path, session / "raw" / "rgb" / path.name, session / "raw" / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return session / path


# ---------------------------------------------------------------------------
# 静态质量分（与“已选集合”无关的部分）
# ---------------------------------------------------------------------------
def static_quality(corners_n: int, lap_var: float, steady: bool, sync_dt_ms: float,
                   *, required: int = _REQUIRED, lap_var_min: float = 60.0,
                   sync_dt_ms_max: float = 30.0) -> dict:
    """静态质量分项：角点完整性 / 清晰度 / 静止性 / 同步误差（均归一到 [0,1]）。"""
    corners_score = 1.0 if corners_n >= required else corners_n / max(required, 1)
    sharp_score = min(1.0, float(lap_var) / max(2.0 * lap_var_min, 1e-6)) if lap_var > 0 else 0.0
    steady_score = 1.0 if steady else 0.0
    if sync_dt_ms == float("inf"):
        sync_score = 0.0
    else:
        sync_score = float(np.clip(1.0 - sync_dt_ms / max(sync_dt_ms_max, 1e-6), 0.0, 1.0))
    return {
        "total": 0.0,
        "corners": round(corners_score, 4),
        "sharpness": round(sharp_score, 4),
        "steady": round(steady_score, 4),
        "sync": round(sync_score, 4),
        "position": 0.0,
        "orientation": 0.0,
        "coverage": 0.0,
        "distance": 0.0,
        "repeat": 0.0,
        "lap_var": round(float(lap_var), 2),
        "n_corners": int(corners_n),
    }


def combine_total(quality: dict, weights: dict[str, float]) -> float:
    """按权重合并分项得分（缺失项按 0 处理），返回 [0,1]。"""
    keys = ("corners", "sharpness", "steady", "sync", "position",
            "orientation", "coverage", "distance", "repeat")
    total_weight = sum(max(float(weights.get(k, 0.0)), 0.0) for k in keys) or 1.0
    total = sum(max(float(weights.get(k, 0.0)), 0.0) * float(quality.get(k, 0.0)) for k in keys)
    return round(total / total_weight, 4)


def format_quality(quality: dict) -> str:
    """质量字典 -> 单行可读文本（日志用）。"""
    return (f"total={quality.get('total', 0):.3f} n={quality.get('n_corners', 0)} "
            f"lap={quality.get('lap_var', 0):.1f} steady={quality.get('steady', 0):.0f} "
            f"sync={quality.get('sync', 0):.2f}")
