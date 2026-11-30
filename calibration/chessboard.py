"""标定板角点检测与物点生成。

标定板：``CHECKERBOARD = (10, 7)``（内角点 列 x 行），``SQUARE_SIZE = 0.030`` m。
物点顺序固定为**行优先**（i 行在外、j 列在内），与 ``cv2.findChessboardCornersSB``
经本模块归一化后的角点顺序一一对应，直接用于 ``solvePnP``。

角点顺序问题（重要）：
- ``findChessboardCornersSB`` 与经典 ``findChessboardCorners`` 对同一块板返回的遍历
  起点可能相差 180°（前者本实现中观测为后者的整体逆序）；两者混用会让不同样本的
  棋盘系定义不一致，进而算错 ``E_T_C``。
- 因此 :func:`detect` 在 SB 成功时会同时跑一次经典法，用**最近点映射**把 SB 的亚像素
  角点重排成经典法的行列顺序（经典法的顺序是板固连、与相机朝向无关的）。
- 若经典法失败、只能返回 SB 原始顺序，``meta['note']`` 会注明；求解器可开启
  ``solver.auto_repair_order`` 做全局一致性修复。
"""
from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

# 标定板内角点 (列, 行) 与方格边长（米）
CHECKERBOARD: tuple[int, int] = (10, 7)
SQUARE_SIZE: float = 0.030

# findChessboardCornersSB 使用的标志
_SB_FLAGS = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
# 经典法回退时的亚像素迭代条件
_SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def object_points(
    square_size: float = SQUARE_SIZE,
    size: tuple[int, int] = CHECKERBOARD,
) -> np.ndarray:
    """生成标定板物点 ``(rows*cols, 3) float64``，单位米。

    板面为 Z=0 平面，坐标原点在第一个内角点：
    ``P[i, j] = (j*square_size, i*square_size, 0)``，i 为行、j 为列，行优先。
    """
    cols, rows = int(size[0]), int(size[1])
    if cols <= 0 or rows <= 0:
        raise ValueError(f"非法的标定板尺寸: {size!r}")
    if square_size <= 0:
        raise ValueError(f"方格边长必须为正: {square_size!r}")
    pattern = np.zeros((rows * cols, 3), dtype=np.float64)
    jj, ii = np.meshgrid(np.arange(cols, dtype=np.float64), np.arange(rows, dtype=np.float64))
    pattern[:, 0] = jj.reshape(-1) * float(square_size)
    pattern[:, 1] = ii.reshape(-1) * float(square_size)
    return pattern


def _as_gray(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr.ndim == 2:
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def _refine_corners(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """经典法角点做 cornerSubPix 亚像素细化。"""
    return cv2.cornerSubPix(
        gray,
        corners.reshape(-1, 1, 2).astype(np.float32),
        (11, 11),
        (-1, -1),
        _SUBPIX_CRITERIA,
    ).reshape(-1, 2)


def _reorder_sb_to_classic(sb: np.ndarray, classic: np.ndarray) -> np.ndarray | None:
    """把 SB 角点重排为经典法顺序（通过最近点一一映射）。

    SB 与经典法位置相差约 0.5px，最近点映射在该稀疏网格（方格 30mm）上唯一；
    若映射不是双射则返回 None，调用方回退到经典法角点。
    """
    sb = sb.reshape(-1, 2).astype(np.float64)
    classic = classic.reshape(-1, 2).astype(np.float64)
    if sb.shape != classic.shape:
        return None
    dist = np.linalg.norm(sb[None, :, :] - classic[:, None, :], axis=2)  # (N_sb? no)
    # dist[a, b] = |classic[a] - sb[b]|
    idx = dist.argmin(axis=1)
    if len(set(idx.tolist())) != len(idx):
        return None
    return sb[idx].astype(np.float32)


def detect(
    img_bgr: np.ndarray,
    size: tuple[int, int] = CHECKERBOARD,
    *,
    with_reorder_check: bool = True,
) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
    """检测标定板内角点。

    参数：
        img_bgr: 图像（BGR 或单通道灰度）。
        size: 内角点 (列, 行)，默认 ``(10, 7)``。
        with_reorder_check: SB 成功时是否额外跑经典法做顺序归一化（默认 True）。

    返回：
        ``(ok, corners, meta)``
        - ``corners``: ``(N, 1, 2) float32``，顺序与 :func:`object_points` 行优先一致；
          失败时 ``None``。
        - ``meta``: 含 ``method``（SB / SB+classic-order / classic）、``elapsed_ms``、
          ``all_points``（是否检测到全部 cols*rows 个点）、``n``、``size`` 等。
    """
    t0 = time.perf_counter()
    cols, rows = int(size[0]), int(size[1])
    n_expected = cols * rows
    meta: dict[str, Any] = {
        "size": [cols, rows],
        "n_expected": n_expected,
        "n": 0,
        "method": "",
        "elapsed_ms": 0.0,
        "all_points": False,
        "order": "row_major",
        "sb_ok": False,
        "classic_ok": False,
        "note": "",
    }
    if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
        meta["note"] = "输入图像为空"
        meta["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return False, None, meta
    meta["width"], meta["height"] = int(img_bgr.shape[1]), int(img_bgr.shape[0])
    gray = _as_gray(img_bgr)
    size_t = (cols, rows)

    # 1) 优先 SB
    try:
        ok_sb, sb_raw = cv2.findChessboardCornersSB(img_bgr, size_t, flags=_SB_FLAGS)
    except cv2.error:
        ok_sb, sb_raw = False, None
    meta["sb_ok"] = bool(ok_sb)

    # 2) 经典法（用于换顺序，或 SB 失败时兜底）
    ok_classic, classic_raw = False, None
    if with_reorder_check or not ok_sb:
        try:
            ok_classic, classic_raw = cv2.findChessboardCorners(gray, size_t)
        except cv2.error:
            ok_classic, classic_raw = False, None
    meta["classic_ok"] = bool(ok_classic)

    corners: np.ndarray | None = None
    if ok_sb and sb_raw is not None:
        sb = sb_raw.reshape(-1, 2).astype(np.float32)
        meta["method"] = "SB"
        if ok_classic and classic_raw is not None:
            reordered = _reorder_sb_to_classic(sb, classic_raw)
            if reordered is not None:
                sb = reordered
                meta["method"] = "SB+classic-order"
            else:  # 映射异常：直接用经典法位置（已确认顺序），保证一致性
                sb = _refine_corners(gray, classic_raw).reshape(-1, 2).astype(np.float32)
                meta["method"] = "classic(SB-order-failed)"
                meta["note"] = "SB 角点重排失败，改用经典法角点"
        else:
            meta["note"] = "经典法失败，返回 SB 原始顺序（若与其他样本混用可能需 auto_repair_order）"
        corners = sb
    elif ok_classic and classic_raw is not None:
        meta["method"] = "classic"
        corners = _refine_corners(gray, classic_raw).reshape(-1, 2).astype(np.float32)
    else:
        meta["note"] = "SB 与经典法均检测失败"
        meta["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return False, None, meta

    if corners is None or corners.shape != (n_expected, 2):
        meta["note"] = f"角点数量异常: {0 if corners is None else corners.shape}"
        meta["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return False, None, meta
    if not np.all(np.isfinite(corners)):
        meta["note"] = "角点含 NaN/Inf"
        meta["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return False, None, meta

    meta["n"] = int(corners.shape[0])
    meta["all_points"] = bool(corners.shape[0] == n_expected)
    meta["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
    return True, corners.reshape(-1, 1, 2).astype(np.float32), meta


def reverse_order(corners: np.ndarray) -> np.ndarray:
    """把角点顺序整体反转（修正 180° 遍历差异，供求解器 auto_repair_order 使用）。"""
    arr = np.asarray(corners).reshape(-1, 2)
    return arr[::-1].copy()
