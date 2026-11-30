"""棋盘（标定板）检测：全板 SB 检测 + 遮挡下的「先验引导角点」检测。

现场场景：棋盘贴在桌面上，**箱底就是棋盘**，箱子和卫生纸会遮住棋盘的一部分。
因此 ``findChessboardCornersSB`` 只对完全可见的板有效；板上物体遮挡时改用
:func:`detect_assisted`：

1. 由「标定会话 → 基座系棋盘位姿先验 ``B_T_G``」（:func:`board_pose_from_session`，
   标定采集时棋盘固定不动，36 个关键帧一致性 ~3.5mm）算出当前相机系先验 ``C_T_G``；
2. 把整块棋盘的 10×7 个内角点按先验投影到当前彩色图，作为**初值**；
3. 对每个初值做 ``cornerSubPix`` 亚像素精化（位移超过阈值即丢弃），并做「棋盘角点
   黑-白对角反差」校验（排除落在箱壁/包装图案上的假角点）；
4. 用 ``solvePnPRansac`` 拟合平面棋盘位姿，内点重投影 RMS 作为置信度。

注意：先验只用于**给角点编号**和提供初值。PnP 本身仍由当前图像角点独立求解；
且理论上「子网格在整板中的平移未知」只会让 ``C_T_G`` 产生板面内平移、不改变
已检测角点的相机系 3D 坐标——所以即使先验有小偏差，深度-PnP 对比依然成立。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from vision.geometry import invert_transform, make_transform, matrix_to_rpy_deg

try:  # 标定端的角点检测/物点实现（已通过真机标定验收，直接复用，不修改）
    from calibration.chessboard import CHECKERBOARD as _CB, SQUARE_SIZE as _SQ
    from calibration.chessboard import detect as _detect_full
    from calibration.chessboard import object_points as _object_points
except Exception:  # pragma: no cover - 兜底：calibration 不可用时自带一份等价实现
    _CB = (10, 7)
    _SQ = 0.030

    def _object_points(square_size: float = 0.03, size: tuple[int, int] = (10, 7)) -> np.ndarray:
        cols, rows = int(size[0]), int(size[1])
        jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
        pts = np.zeros((rows * cols, 3), dtype=np.float64)
        pts[:, 0] = jj.reshape(-1) * square_size
        pts[:, 1] = ii.reshape(-1) * square_size
        return pts

    def _detect_full(img: np.ndarray, size: tuple[int, int] = (10, 7)) -> tuple[bool, Any, dict]:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCornersSB(
            gray, size, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        return ok, (corners.reshape(-1, 2) if ok else None), {"method": "sb_fallback"}


@dataclass
class BoardDetection:
    """一次棋盘检测的结果（全部在相机系/基座系，平移米）。"""

    T_C_G: np.ndarray            # 4x4，棋盘 -> 相机（米）
    T_B_G: Optional[np.ndarray]  # 4x4，棋盘 -> 基座（米）；无末端位姿时为 None
    corners_px: np.ndarray       # (N,2) 检测到的角点像素
    indices: np.ndarray          # (N,) 每个角点在整板 10x7 网格中的线性编号
    n_visible: int               # 检测到的内角点数（整板 70）
    reproj_rms_px: float         # 内点重投影 RMS（像素）
    n_inliers: int               # RANSAC 内点数
    source: str                  # "full" | "prior_assisted"
    center_B: Optional[np.ndarray] = None   # 棋盘中心在基座系（米）
    normal_B: Optional[np.ndarray] = None   # 棋盘法向在基座系（单位向量，指向板外/桌面法向）
    rpy_deg: Optional[tuple[float, float, float]] = None  # B_T_G 的 RPY(ZYX)
    confidence: float = 0.0      # 0~1，综合可见角点数与重投影误差

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "n_visible": int(self.n_visible),
            "n_inliers": int(self.n_inliers),
            "reproj_rms_px": float(self.reproj_rms_px),
            "confidence": float(self.confidence),
            "T_C_G": self.T_C_G.tolist(),
            "T_B_G": None if self.T_B_G is None else self.T_B_G.tolist(),
            "center_B": None if self.center_B is None else self.center_B.tolist(),
            "normal_B": None if self.normal_B is None else self.normal_B.tolist(),
            "rpy_deg": None if self.rpy_deg is None else list(self.rpy_deg),
        }


def object_points(cols: int = 10, rows: int = 7, square_m: float = 0.030) -> np.ndarray:
    """棋盘物点 (cols*rows, 3)，行优先，板面 Z=0，原点在第一个内角点。"""
    return _object_points(square_size=float(square_m), size=(int(cols), int(rows)))


def _solve_pose(obj: np.ndarray, img: np.ndarray, K: np.ndarray,
                dist: np.ndarray) -> tuple[np.ndarray, float]:
    """平面棋盘 PnP（IPPE + LM 精化），返回 ``(C_T_G, 重投影 RMS px)``。"""
    obj = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(img, dtype=np.float64).reshape(-1, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP(IPPE) 失败")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2).sum(axis=1).mean()))
    R, _ = cv2.Rodrigues(rvec)
    return make_transform(R, tvec.ravel()), rms


def detect_full(bgr: np.ndarray, cols: int = 10, rows: int = 7,
                square_m: float = 0.030, K: Optional[np.ndarray] = None,
                dist: Optional[np.ndarray] = None) -> Optional[BoardDetection]:
    """整板完全可见时：``findChessboardCornersSB`` 直接检测 + PnP。失败返回 None。"""
    ok, corners, meta = _detect_full(bgr, size=(int(cols), int(rows)))
    if not ok or corners is None:
        return None
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if K is None or dist is None:
        # 无内参时只返回角点（供调用方自行 PnP）
        return BoardDetection(T_C_G=np.eye(4), T_B_G=None, corners_px=corners,
                              indices=np.arange(corners.shape[0]), n_visible=corners.shape[0],
                              reproj_rms_px=float("nan"), n_inliers=0, source="full",
                              confidence=0.5)
    obj = object_points(cols, rows, square_m)
    T_C_G, rms = _solve_pose(obj, corners, K, dist)
    return BoardDetection(T_C_G=T_C_G, T_B_G=None, corners_px=corners,
                          indices=np.arange(corners.shape[0]), n_visible=corners.shape[0],
                          reproj_rms_px=rms, n_inliers=corners.shape[0], source="full",
                          confidence=float(np.clip(1.0 - rms / 2.0, 0.0, 1.0)))


def _checker_contrast(gray: np.ndarray, u: float, v: float, r: int = 8) -> float:
    """棋盘角点的「黑白对角反差」：两组对角象素均值之差的绝对值。

    真棋盘角点两对角象限异色，反差大；落在箱子/包装印刷图案上的点通常不满足。
    ``IndexError`` 时返回 0。
    """
    h, w = gray.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if not (r <= ui < w - r and r <= vi < h - r):  # 注意按取整后的整数坐标判边界
        return 0.0
    a = (float(gray[vi - r, ui - r]) + float(gray[vi + r, ui + r])) * 0.5
    b = (float(gray[vi - r, ui + r]) + float(gray[vi + r, ui - r])) * 0.5
    return abs(a - b)


def detect_assisted(
    bgr: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    prior_T_C_G: np.ndarray,
    *,
    cols: int = 10,
    rows: int = 7,
    square_m: float = 0.030,
    corner_window: int = 7,
    max_shift_px: float = 3.5,
    min_contrast: float = 15.0,
    ransac_px: float = 2.0,
    min_corners: int = 8,
) -> Optional[BoardDetection]:
    """遮挡场景：用先验 ``prior_T_C_G`` 投影初值 -> cornerSubPix -> RANSAC PnP。"""
    obj = object_points(cols, rows, square_m)
    rvec, _ = cv2.Rodrigues(np.asarray(prior_T_C_G, dtype=np.float64)[:3, :3])
    tvec = np.asarray(prior_T_C_G, dtype=np.float64)[:3, 3].reshape(3, 1)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape[:2]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    accepted: list[int] = []
    refined: list[np.ndarray] = []
    for k, (u, v) in enumerate(proj):
        if not (6 <= u < w - 6 and 6 <= v < h - 6):
            continue
        init = np.array([[u, v]], dtype=np.float32)
        try:
            r = cv2.cornerSubPix(gray, init.copy(), (corner_window, corner_window), (-1, -1),
                                 criteria).ravel()
        except cv2.error:
            continue
        if float(np.linalg.norm(r - [u, v])) > max_shift_px:
            continue
        if _checker_contrast(gray, float(r[0]), float(r[1]), r=8) < min_contrast:
            continue
        accepted.append(k)
        refined.append(r.astype(np.float64))
    if len(accepted) < min_corners:
        return None
    obj_sel = obj[accepted]
    img_sel = np.asarray(refined, dtype=np.float64)
    ok, rvec2, tvec2, inliers = cv2.solvePnPRansac(
        obj_sel, img_sel.reshape(-1, 1, 2), K, dist, reprojectionError=float(ransac_px),
        iterationsCount=300, flags=cv2.SOLVEPNP_IPPE)
    if not ok or inliers is None or len(inliers) < min_corners:
        return None
    inl = np.asarray(inliers).ravel()
    obj_in = obj_sel[inl]
    img_in = img_sel[inl]
    rvec2, tvec2 = cv2.solvePnPRefineLM(obj_in, img_in.reshape(-1, 1, 2), K, dist, rvec2, tvec2)
    proj2, _ = cv2.projectPoints(obj_in, rvec2, tvec2, K, dist)
    rms = float(np.sqrt(((proj2.reshape(-1, 2) - img_in) ** 2).sum(axis=1).mean()))
    R, _ = cv2.Rodrigues(rvec2)
    T_C_G = make_transform(R, tvec2.ravel())
    confidence = float(np.clip((len(inl) / 12.0) * np.clip(1.0 - rms / 2.0, 0.0, 1.0), 0.0, 1.0))
    indices = np.asarray(accepted, dtype=int)[inl]
    return BoardDetection(T_C_G=T_C_G, T_B_G=None, corners_px=img_in, indices=indices,
                          n_visible=len(inl), reproj_rms_px=rms, n_inliers=len(inl),
                          source="prior_assisted", confidence=confidence)


def with_base_pose(det: BoardDetection, T_BE: np.ndarray, T_EC: np.ndarray,
                   cols: int = 10, rows: int = 7, square_m: float = 0.030) -> BoardDetection:
    """给检测结果补上基座系位姿 ``B_T_G = B_T_E · E_T_C · C_T_G`` 与中心/法向。"""
    T_B_G = np.asarray(T_BE, np.float64) @ np.asarray(T_EC, np.float64) @ det.T_C_G
    det.T_B_G = T_B_G
    R = T_B_G[:3, :3]
    c_local = np.array([(cols - 1) * square_m / 2.0, (rows - 1) * square_m / 2.0, 0.0])
    det.center_B = R @ c_local + T_B_G[:3, 3]
    det.normal_B = R @ np.array([0.0, 0.0, 1.0])
    det.rpy_deg = matrix_to_rpy_deg(R)
    return det


# ---------------------------------------------------------------- 先验：来自标定会话
def _rpy_deg_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    from vision.geometry import rpy_deg_to_matrix
    return rpy_deg_to_matrix(rx, ry, rz)


def _average_transform(mats: Sequence[np.ndarray]) -> np.ndarray:
    """位姿平均：平移取均值，旋转用四元数平均（scipy 缺失时退回旋转向量均值）。"""
    mats = np.asarray(mats, dtype=np.float64)
    t = mats[:, :3, 3].mean(axis=0)
    try:
        from scipy.spatial.transform import Rotation as R
        rot = R.from_matrix(mats[:, :3, :3]).mean().as_matrix()
    except Exception:  # pragma: no cover
        rv = np.array([cv2.Rodrigues(m[:3, :3])[0].ravel() for m in mats])
        ref = rv[0]
        rv2 = np.array([v if np.dot(v, ref) >= 0 else -v for v in rv])
        rot = cv2.Rodrigues(rv2.mean(axis=0).reshape(3, 1))[0]
    return make_transform(rot, t)


def board_pose_from_session(
    session_dir: str | Path,
    T_EC: np.ndarray,
    *,
    cols: int = 10,
    rows: int = 7,
    square_m: float = 0.030,
    max_frames: int = 36,
) -> tuple[np.ndarray, dict[str, Any]]:
    """从标定会话反算「基座系棋盘位姿先验」 ``B_T_G``（棋盘采集期间固定不动）。

    读 ``keyframes/samples.json`` + ``keyframes/corners/*.json`` + ``camera_intrinsics.yaml``，
    每帧 ``C_T_G = solvePnP``、``B_T_E = 机器人位姿`` → ``B_T_G``，再做位姿平均。
    返回 ``(B_T_G 4x4, stats)``；无有效样本时抛 RuntimeError。
    """
    session_dir = Path(session_dir)
    samples_path = session_dir / "keyframes" / "samples.json"
    if not samples_path.is_file():
        raise RuntimeError(f"找不到标定会话样本: {samples_path}")
    intr_path = session_dir / "camera_intrinsics.yaml"
    import yaml
    with open(intr_path, "r", encoding="utf-8") as fh:
        intr = yaml.safe_load(fh)
    K = np.array([[float(intr["fx"]), 0.0, float(intr["cx"])],
                  [0.0, float(intr["fy"]), float(intr["cy"])], [0.0, 0.0, 1.0]])
    dist = np.array([float(intr.get("k1", 0.0)), float(intr.get("k2", 0.0)),
                     float(intr.get("p1", 0.0)), float(intr.get("p2", 0.0)),
                     float(intr.get("k3", 0.0))])
    with open(samples_path, "r", encoding="utf-8") as fh:
        samples = json.load(fh)
    obj = object_points(cols, rows, square_m)
    poses: list[np.ndarray] = []
    for rec in samples[: max(1, int(max_frames))]:
        corners_file = session_dir / str(rec.get("corners_file", ""))
        if not corners_file.is_file():
            continue
        with open(corners_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        corners = np.asarray(data.get("corners", data), dtype=np.float64).reshape(-1, 1, 2)
        if corners.shape[0] != obj.shape[0]:
            continue
        try:
            T_C_G, _ = _solve_pose(obj, corners, K, dist)
        except RuntimeError:
            continue
        ep = rec.get("robot", {}).get("end_pose", {})
        if not {"x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"} <= set(ep):
            continue
        T_B_E = np.eye(4)
        T_B_E[:3, :3] = _rpy_deg_to_matrix(ep["rx_deg"], ep["ry_deg"], ep["rz_deg"])
        T_B_E[:3, 3] = np.array([ep["x_mm"], ep["y_mm"], ep["z_mm"]], np.float64) / 1000.0
        poses.append(T_B_E @ np.asarray(T_EC, np.float64) @ T_C_G)
    if not poses:
        raise RuntimeError(f"会话 {session_dir} 没有可用于先验的有效样本")
    T_B_G = _average_transform(poses)
    trans = np.array([p[:3, 3] for p in poses])
    rots = np.array([p[:3, :3] for p in poses])
    ang = [float(np.degrees(np.arccos(np.clip((np.trace(rots[0].T @ R) - 1) / 2, -1, 1))))
           for R in rots]
    stats = {
        "session": str(session_dir),
        "n": len(poses),
        "trans_mean_m": trans.mean(axis=0).tolist(),
        "trans_std_mm": (trans.std(axis=0) * 1000.0).tolist(),
        "rot_spread_deg": {"mean": float(np.mean(ang)), "max": float(np.max(ang))},
        "T_B_G_rpy_deg": list(matrix_to_rpy_deg(T_B_G[:3, :3])),
    }
    return T_B_G, stats


def prior_in_camera(T_B_G: np.ndarray, T_B_E: np.ndarray, T_EC: np.ndarray) -> np.ndarray:
    """基座系棋盘先验 -> 当前相机系：``C_T_G = (B_T_E · E_T_C)^-1 · B_T_G``。"""
    return invert_transform(np.asarray(T_B_E) @ np.asarray(T_EC)) @ np.asarray(T_B_G)
