"""手眼标定求解：solvePnP 求 ``C_T_G``，再跑 5 种 cv2.calibrateHandEye 求 ``E_T_C``。

坐标链（全工程统一）：
    ``B_T_G = B_T_E @ E_T_C @ C_T_G``
- ``B_T_E``：末端(EE)在基座(base)系位姿，来自 session 的 robot.end_pose；
- ``E_T_C``：相机(camera)在末端系位姿，**待求**；
- ``C_T_G``：标定板(target/Grid)在相机系位姿，由 solvePnP 得到。

单位：内部平移米；``cv2.calibrateHandEye`` 的输入/输出平移单位一致，故输出米。
对每种方法计算基座系棋盘位姿 ``B_T_G`` 的离散度（mm / deg）与每样本重投影误差（px），
据此选 ``best_method`` 并写出 results/handeye.yaml、errors.csv、report.json。

自检（无硬件、合成数据）：
    ``python3 -m calibration.handeye_solver --selftest``
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Sequence

import cv2
import numpy as np

from . import chessboard
from .config import CalibrationConfig
from .session import Session
from .transforms import (
    make_transform,
    per_sample_errors,
    pose_metrics,
    quaternion_xyzw,
    rotation_vector,
    rot_angle_deg,
)

PNP_METHODS: dict[str, int] = {
    "IPPE": cv2.SOLVEPNP_IPPE,
    "ITERATIVE": cv2.SOLVEPNP_ITERATIVE,
}
HAND_EYE_METHODS: dict[str, int] = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


class SolverError(RuntimeError):
    """求解失败（样本不足、方法非法等）。"""


@dataclass
class BoardPose:
    """单个样本的 solvePnP 结果：棋盘在相机系的位姿。"""

    index: int
    R_CG: np.ndarray
    t_CG: np.ndarray
    reproj_px: float
    pnp_method: str
    seq: Any = ""
    sample_id: str = ""
    order_repaired: bool = False

    @property
    def T_CG(self) -> np.ndarray:
        return make_transform(self.R_CG, self.t_CG)


@dataclass
class SolverOutput:
    """一次完整求解的结果容器（序列化前保持 numpy 便于计算）。"""

    meta: dict[str, Any]
    methods: dict[str, dict[str, Any]]
    best_method: str
    best_reason: str
    poses: list[BoardPose]
    rejected: list[dict[str, Any]] = field(default_factory=list)
    repaired: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    thresholds: dict[str, Any] = field(default_factory=dict)
    holdout: dict[str, Any] | None = None


# ----------------------------------------------------------------------------
# 单样本 PnP
# ----------------------------------------------------------------------------
def estimate_board_pose(
    corners: np.ndarray,
    object_points: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    pnp_methods: Sequence[str] = ("IPPE", "ITERATIVE"),
) -> tuple[np.ndarray, np.ndarray, float, str] | None:
    """solvePnP 求 ``C_T_G``；尝试多种 PnP 方法取重投影误差最小者。

    返回 ``(R_CG, t_CG, mean_reproj_px, method_name)``，全部失败返回 None。
    """
    img_pts = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    obj_pts = np.asarray(object_points, dtype=np.float64).reshape(-1, 1, 3)
    best: tuple[np.ndarray, np.ndarray, float, str] | None = None
    for name in pnp_methods:
        key = str(name).upper()
        if key not in PNP_METHODS:
            raise SolverError(f"不支持的 solvePnP 方法: {name}（可选 {list(PNP_METHODS)}）")
        try:
            ok, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, K, dist, flags=PNP_METHODS[key]
            )
        except cv2.error:
            continue
        if not ok or rvec is None or tvec is None:
            continue
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        err = float(
            np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1).mean()
        )
        if not np.isfinite(err):
            continue
        R = cv2.Rodrigues(rvec)[0]
        t = np.asarray(tvec, dtype=np.float64).reshape(3)
        if best is None or err < best[2]:
            best = (R, t, err, key)
    return best


# ----------------------------------------------------------------------------
# calibrateHandEye
# ----------------------------------------------------------------------------
def _solve_handeye_cv(
    poses: Sequence[BoardPose],
    samples: Sequence[Any],
    method_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """调用 cv2.calibrateHandEye，返回 ``(R_EC, t_EC)``（平移米）。"""
    key = str(method_name).upper()
    if key not in HAND_EYE_METHODS:
        raise SolverError(
            f"不支持的手眼方法: {method_name}（可选 {list(HAND_EYE_METHODS)}）"
        )
    Rs_g2b = [np.ascontiguousarray(s.R_BE, dtype=np.float64) for s in samples]
    ts_g2b = [np.ascontiguousarray(s.t_BE.reshape(3, 1), dtype=np.float64) for s in samples]
    Rs_t2c = [np.ascontiguousarray(p.R_CG, dtype=np.float64) for p in poses]
    ts_t2c = [np.ascontiguousarray(p.t_CG.reshape(3, 1), dtype=np.float64) for p in poses]
    try:
        R, t = cv2.calibrateHandEye(
            Rs_g2b, ts_g2b, Rs_t2c, ts_t2c, method=HAND_EYE_METHODS[key]
        )
    except cv2.error as exc:  # 退化位形等
        raise SolverError(f"{key} 求解失败: {exc}") from exc
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        raise SolverError(f"{key} 求解结果含 NaN/Inf")
    return R, t


def _is_valid_rotation(R: np.ndarray, tol: float = 1e-5) -> bool:
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        return False
    return bool(
        abs(np.linalg.det(R) - 1.0) < tol and np.linalg.norm(R @ R.T - np.eye(3)) < tol
    )


def _consistency_metrics(
    poses: Sequence[BoardPose], samples: Sequence[Any], R_EC: np.ndarray, t_EC: np.ndarray
) -> dict[str, float]:
    """计算 ``B_T_G`` 的离散度指标（mm / deg）。"""
    T_EC = make_transform(R_EC, t_EC)
    Ts = [s.T_BE @ T_EC @ p.T_CG for s, p in zip(samples, poses)]
    return pose_metrics(Ts)


# ----------------------------------------------------------------------------
# 角点顺序自动修复
# ----------------------------------------------------------------------------
def _repair_orders(
    session: Session,
    cfg: CalibrationConfig,
    poses: dict[int, BoardPose],
    indices: list[int],
) -> list[dict[str, Any]]:
    """检测并修复与其他样本不一致的角点顺序（180° 遍历差异）。

    思路：
    1. 先假设顺序正确解一次 TSAI 得到 ``E_T_C``，计算各样本 ``B_T_G``；
    2. 顺序翻转的样本其 ``B_T_G`` 相对多数样本会多绕板面法向转约 180°（并伴随板面内平移），
       因此按两两旋转夹角 + 平移找“主导簇”（邻居数最多的样本）作为参考；
    3. 对不在主导簇内的样本，尝试把角点整体反转后重估，若与参考一致则采纳。

    若不存在明显主导簇（例如两种约定各占一半），不修改并交由报告提示。
    """
    if not cfg.solver.auto_repair_order or len(indices) < 4:
        return []
    samples = [session.samples[i] for i in indices]
    ordered = [poses[i] for i in indices]
    try:
        R_EC, t_EC = _solve_handeye_cv(ordered, samples, "TSAI")
    except SolverError:
        return []
    T_EC = make_transform(R_EC, t_EC)
    Ts = [s.T_BE @ T_EC @ p.T_CG for s, p in zip(samples, ordered)]
    n = len(Ts)
    rot_thr = float(cfg.solver.repair_rot_deg)
    # 说明：角点顺序翻转后 B_T_G 的平移误差会被劣质 E_T_C 放大，故主导簇只按旋转判定；
    # 平移仅做量级 sanity 检查（板子在基座系内，偏差不应超过 1m）。
    trans_sanity_m = max(0.5, float(cfg.solver.repair_trans_mm) / 1000.0)
    agree = np.zeros((n, n), dtype=bool)
    for a in range(n):
        for b in range(a + 1, n):
            dr = rot_angle_deg(Ts[a][:3, :3], Ts[b][:3, :3])
            dt = float(np.linalg.norm(Ts[a][:3, 3] - Ts[b][:3, 3]))
            agree[a, b] = agree[b, a] = bool(dr < rot_thr and dt < trans_sanity_m)
    np.fill_diagonal(agree, True)
    counts = agree.sum(axis=1)
    ref = int(np.argmax(counts))
    if counts[ref] <= n / 2 or counts[ref] == n:
        return []  # 无主导簇（可能整体约定翻转）或全部一致，无需修复
    flagged = [k for k in range(n) if not agree[ref, k]]
    ref_T = Ts[ref]
    repairs: list[dict[str, Any]] = []
    for k in flagged:
        idx = indices[k]
        sample = session.samples[idx]
        estimate = estimate_board_pose(
            chessboard.reverse_order(sample.corners),
            session.object_points,
            session.intrinsics.K,
            session.intrinsics.dist,
            cfg.solver.pnp_methods,
        )
        if estimate is None:
            continue
        R, t, err, pnp_name = estimate
        T_cand = sample.T_BE @ T_EC @ make_transform(R, t)
        agrees = bool(rot_angle_deg(T_cand[:3, :3], ref_T[:3, :3]) < rot_thr)
        agrees = agrees and float(np.linalg.norm(T_cand[:3, 3] - ref_T[:3, 3])) < trans_sanity_m
        if not agrees:
            continue
        poses[idx] = BoardPose(
            index=idx,
            R_CG=R,
            t_CG=t,
            reproj_px=err,
            pnp_method=pnp_name,
            seq=sample.seq,
            sample_id=sample.sample_id,
            order_repaired=True,
        )
        repairs.append(
            {"index": idx, "seq": getattr(sample, "seq", idx), "action": "reverse_corners"}
        )
    return repairs


# ----------------------------------------------------------------------------
# 主求解
# ----------------------------------------------------------------------------
def solve_handeye(
    session: Session,
    cfg: CalibrationConfig,
    indices: Sequence[int] | None = None,
    method_names: Sequence[str] | None = None,
) -> SolverOutput:
    """执行完整求解链，返回 :class:`SolverOutput`（含每方法 ``E_T_C`` 与指标）。"""
    warnings: list[str] = list(session.warnings)
    all_indices = list(range(len(session.samples))) if indices is None else list(indices)
    if len(all_indices) < 3:
        raise SolverError(f"参与求解的样本仅 {len(all_indices)} 个（至少 3 个）")
    methods_to_run = [str(m).upper() for m in (method_names or cfg.solver.handeye_methods)]
    for name in methods_to_run:
        if name not in HAND_EYE_METHODS:
            raise SolverError(f"不支持的手眼方法: {name}（可选 {list(HAND_EYE_METHODS)}）")

    K = session.intrinsics.K
    dist = session.intrinsics.dist
    objp = session.object_points

    # 1) 逐样本 solvePnP
    poses: dict[int, BoardPose] = {}
    rejected: list[dict[str, Any]] = []
    for idx in all_indices:
        sample = session.samples[idx]
        estimate = estimate_board_pose(sample.corners, objp, K, dist, cfg.solver.pnp_methods)
        if estimate is None:
            rejected.append(
                {"index": idx, "seq": sample.seq, "reason": "solvePnP 失败", "reproj_px": None}
            )
            continue
        R, t, err, pnp_name = estimate
        if err > float(cfg.solver.reproj_reject_px):
            rejected.append(
                {
                    "index": idx,
                    "seq": sample.seq,
                    "reason": f"重投影误差 {err:.3f}px 超过阈值",
                    "reproj_px": err,
                }
            )
            continue
        poses[idx] = BoardPose(
            index=idx,
            R_CG=R,
            t_CG=t,
            reproj_px=err,
            pnp_method=pnp_name,
            seq=sample.seq,
            sample_id=sample.sample_id,
        )

    if len(poses) < 3:
        raise SolverError(
            f"通过重投影筛选的样本仅 {len(poses)} 个（至少 3 个）；"
            f"拒绝原因: {rejected}"
        )
    indices = sorted(poses)
    if rejected:
        warnings.append(f"{len(rejected)} 个样本因 PnP/重投影误差被剔除")

    # 2) 角点顺序自动修复
    repaired = _repair_orders(session, cfg, poses, indices)
    if repaired:
        warnings.append(f"自动修复角点顺序的样本: {[r['index'] for r in repaired]}")

    samples = [session.samples[i] for i in indices]
    ordered = [poses[i] for i in indices]

    # 3) 逐方法求解 + 指标
    methods: dict[str, dict[str, Any]] = {}
    thr_t = float(cfg.thresholds.consistency_trans_std_mm)
    thr_r = float(cfg.thresholds.consistency_rot_std_deg)
    for name in methods_to_run:
        item: dict[str, Any] = {"valid": False, "error": ""}
        try:
            R_EC, t_EC = _solve_handeye_cv(ordered, samples, name)
        except SolverError as exc:
            item["error"] = str(exc)
            methods[name] = item
            continue
        if not _is_valid_rotation(R_EC):
            item["error"] = "旋转矩阵非正交/行列式异常"
            methods[name] = item
            continue
        metrics = _consistency_metrics(ordered, samples, R_EC, t_EC)
        reproj = np.array([p.reproj_px for p in ordered], dtype=np.float64)
        metrics["reproj_mean_px"] = float(reproj.mean())
        metrics["reproj_max_px"] = float(reproj.max())
        score = metrics["trans_std_mm"] / thr_t + metrics["rot_std_deg"] / thr_r
        item.update(
            {
                "valid": True,
                "E_T_C": make_transform(R_EC, t_EC),
                "R_EC": R_EC,
                "t_EC": t_EC,
                "rotation_vector_rad": rotation_vector(R_EC),
                "quaternion_xyzw": np.asarray(quaternion_xyzw(R_EC)),
                "metrics": metrics,
                "consistency_score": float(score),
                "passed": bool(
                    metrics["trans_std_mm"] <= thr_t and metrics["rot_std_deg"] <= thr_r
                ),
            }
        )
        # 每样本误差（相对均值 B_T_G）
        T_EC = make_transform(R_EC, t_EC)
        Ts = [s.T_BE @ T_EC @ p.T_CG for s, p in zip(samples, ordered)]
        item["_sample_errors"] = per_sample_errors(Ts)
        methods[name] = item

    valid_names = [n for n, m in methods.items() if m.get("valid")]
    if not valid_names:
        raise SolverError(f"所有手眼方法均失败: {methods}")
    best = min(valid_names, key=lambda n: float(methods[n]["consistency_score"]))
    best_reason = (
        "按归一化一致性误差 score = trans_std_mm/threshold_trans + rot_std_deg/threshold_rot "
        "取最小（越小越一致）"
    )
    if len(valid_names) < len(methods_to_run):
        warnings.append(f"部分方法失败: {[n for n in methods_to_run if n not in valid_names]}")

    meta = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "session": str(session.path),
        "n_samples_total": len(session.samples),
        "n_samples_used": len(samples),
        "used_indices": indices,
        "board": {
            "cols": session.board.cols,
            "rows": session.board.rows,
            "square_m": session.board.square_m,
        },
        "rpy_convention": cfg.solver.rpy_convention,
        "units": {
            "translation": "m",
            "translation_note": "内部计算与 E_T_C_m 均用米；E_T_C_mm 同时给出毫米",
            "angle_output": "deg（旋转向量另给 rad）",
        },
        "intrinsics": session.intrinsics.as_dict(),
        "pnp_methods": list(cfg.solver.pnp_methods),
        "handeye_methods": methods_to_run,
        "thresholds": {
            "consistency_trans_std_mm": thr_t,
            "consistency_rot_std_deg": thr_r,
            "reproj_reject_px": float(cfg.solver.reproj_reject_px),
        },
        "metrics_definition": (
            "trans_std_mm=各样本B_T_G平移相对均值的RMS(mm)；trans_range_mm=两两最大距离(mm)；"
            "rot_std_deg=各样本B_T_G旋转相对均值夹角的RMS(deg)；rot_range_deg=两两最大夹角(deg)；"
            "reproj_*_px=各样本棋盘重投影误差"
        ),
    }
    thresholds = dict(cfg.thresholds.__dict__)
    thresholds["best_method_passed"] = bool(methods[best]["passed"])
    return SolverOutput(
        meta=meta,
        methods=methods,
        best_method=best,
        best_reason=best_reason,
        poses=[poses[i] for i in indices],
        rejected=rejected,
        repaired=repaired,
        warnings=warnings,
        thresholds=thresholds,
    )


def main(argv=None):
    """兼容 `python3 -m calibration.handeye_solver --selftest` 的入口。"""
    from .cli import run_cli

    return run_cli(argv, prog="python3 -m calibration.handeye_solver")


if __name__ == "__main__":
    import sys as _sys

    _sys.exit(main())
