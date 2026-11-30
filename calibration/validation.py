"""留出验证：训练/验证集划分，用验证集评估 ``E_T_C`` 的一致性。

默认策略：按样本序号每隔 k 个取 1 个作验证集（``validation.holdout_stride``，默认 5），
也可用 ``--holdout`` / 配置 ``holdout_ids`` 显式指定样本 id 或 seq。

评估定义（与求解阶段一致）：``B_T_G = B_T_E @ E_T_C @ C_T_G``。
验证集样本只参与 PnP（得到 ``C_T_G``）与位姿链计算，**不参与** ``E_T_C`` 求解；
报告其 ``B_T_G`` 相对训练集均值棋盘位姿的位置/姿态误差，并与训练集离散度对比。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from .config import CalibrationConfig
from .handeye_solver import BoardPose, SolverOutput, estimate_board_pose
from .session import Session
from .transforms import (
    make_transform,
    mean_rotation,
    pose_metrics,
    rot_angle_deg,
    split_transform,
)


class ValidationError(RuntimeError):
    """留出验证失败（样本不足、id 不匹配等）。"""


def holdout_split(
    session: Session,
    cfg: CalibrationConfig,
    n_samples: int | None = None,
) -> tuple[list[int], list[int]]:
    """返回 (train_indices, holdout_indices)。

    优先级：显式 ``holdout_ids`` > ``holdout_stride``（每隔 k 个取 1）。
    保证训练集至少 3 个样本；样本太少时抛 :class:`ValidationError`。
    """
    n = int(n_samples if n_samples is not None else len(session.samples))
    if n < 4:
        raise ValidationError(f"样本数 {n} 太少，无法做留出验证（至少 4 个）")
    explicit = list(cfg.validation.holdout_ids or [])
    if explicit:
        wanted = {str(v) for v in explicit}
        hold: list[int] = []
        for idx, sample in enumerate(session.samples):
            if str(sample.sample_id) in wanted or str(sample.seq) in wanted or str(idx) in wanted:
                hold.append(idx)
        if not hold:
            raise ValidationError(
                f"holdout_ids={explicit} 未匹配到任何样本（可用 sample_id={[s.sample_id for s in session.samples]}）"
            )
        train = [i for i in range(n) if i not in set(hold)]
        if len(train) < 3:
            raise ValidationError(f"显式留出后训练集仅 {len(train)} 个样本（至少 3 个）")
        return train, hold

    stride = max(2, int(cfg.validation.holdout_stride or 5))
    hold = [i for i in range(n) if i % stride == 0]
    max_hold = max(1, n - 3)
    if len(hold) > max_hold:
        hold = hold[:max_hold]
    train = [i for i in range(n) if i not in set(hold)]
    if not hold:
        hold = [n - 1]
        train = list(range(n - 1))
    return train, hold


def _compute_poses(
    session: Session, cfg: CalibrationConfig, indices: Sequence[int]
) -> tuple[dict[int, BoardPose], list[dict[str, Any]]]:
    """对指定样本做 solvePnP，返回 (poses, 被跳过样本信息)。"""
    poses: dict[int, BoardPose] = {}
    skipped: list[dict[str, Any]] = []
    objp = session.object_points
    K = session.intrinsics.K
    dist = session.intrinsics.dist
    for idx in indices:
        sample = session.samples[idx]
        estimate = estimate_board_pose(sample.corners, objp, K, dist, cfg.solver.pnp_methods)
        if estimate is None:
            skipped.append({"index": idx, "reason": "solvePnP 失败"})
            continue
        R, t, err, pnp_name = estimate
        if err > float(cfg.solver.reproj_reject_px):
            skipped.append({"index": idx, "reason": f"重投影 {err:.3f}px 超阈值"})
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
    return poses, skipped


def _split_stats(
    train_Ts: Sequence[np.ndarray],
    hold_Ts: Sequence[np.ndarray],
) -> dict[str, Any]:
    """训练集离散度 + 验证集相对训练集均值的误差。"""
    train_metrics = pose_metrics(train_Ts)
    t_mean = np.mean([T[:3, 3] for T in train_Ts], axis=0)
    R_mean = mean_rotation([T[:3, :3] for T in train_Ts])
    hold_t = np.array([np.linalg.norm(T[:3, 3] - t_mean) * 1000.0 for T in hold_Ts])
    hold_r = np.array([rot_angle_deg(T[:3, :3], R_mean) for T in hold_Ts])
    hold_metrics = pose_metrics(hold_Ts)
    return {
        "train": {
            "trans_std_mm": train_metrics["trans_std_mm"],
            "trans_range_mm": train_metrics["trans_range_mm"],
            "rot_std_deg": train_metrics["rot_std_deg"],
            "rot_range_deg": train_metrics["rot_range_deg"],
            "trans_err_mm": train_metrics["trans_std_mm"],
            "rot_err_deg": train_metrics["rot_std_deg"],
        },
        "holdout": {
            "trans_err_mm": float(np.sqrt(np.mean(hold_t**2))),
            "trans_max_err_mm": float(hold_t.max()) if len(hold_t) else 0.0,
            "rot_err_deg": float(np.sqrt(np.mean(hold_r**2))),
            "rot_max_err_deg": float(hold_r.max()) if len(hold_r) else 0.0,
            "dispersion": hold_metrics,
            "per_sample": [
                {
                    "trans_err_mm": float(hold_t[i]),
                    "rot_err_deg": float(hold_r[i]),
                }
                for i in range(len(hold_t))
            ],
        },
    }


def evaluate_holdout(
    session: Session,
    cfg: CalibrationConfig,
    R_EC: np.ndarray,
    t_EC: np.ndarray,
    train_indices: Sequence[int],
    holdout_indices: Sequence[int],
    method: str = "external",
) -> dict[str, Any]:
    """用给定 ``E_T_C`` 评估训练集/验证集的一致性，返回可 JSON 序列化的字典。"""
    train_poses, train_skipped = _compute_poses(session, cfg, train_indices)
    hold_poses, hold_skipped = _compute_poses(session, cfg, holdout_indices)
    if len(train_poses) < 1 or len(hold_poses) < 1:
        raise ValidationError(
            f"可用样本不足：训练 {len(train_poses)} 个，验证 {len(hold_poses)} 个"
            f"（跳过: {train_skipped + hold_skipped}）"
        )
    T_EC = make_transform(R_EC, t_EC)
    train_Ts = [
        session.samples[i].T_BE @ T_EC @ p.T_CG for i, p in sorted(train_poses.items())
    ]
    hold_Ts = [
        session.samples[i].T_BE @ T_EC @ p.T_CG for i, p in sorted(hold_poses.items())
    ]
    stats = _split_stats(train_Ts, hold_Ts)
    thr_t = float(cfg.thresholds.holdout_trans_err_mm)
    thr_r = float(cfg.thresholds.holdout_rot_err_deg)
    passed = bool(
        stats["holdout"]["trans_err_mm"] <= thr_t and stats["holdout"]["rot_err_deg"] <= thr_r
    )
    E = T_EC
    return {
        "method": method,
        "E_T_C_m": E.tolist(),
        "n_train": len(train_Ts),
        "n_holdout": len(hold_Ts),
        "train_indices": sorted(train_poses),
        "holdout_indices": sorted(hold_poses),
        "skipped": train_skipped + hold_skipped,
        "train": stats["train"],
        "holdout": stats["holdout"],
        "thresholds": {"holdout_trans_err_mm": thr_t, "holdout_rot_err_deg": thr_r},
        "passed": passed,
    }


def validate_result(
    result: SolverOutput,
    session: Session,
    cfg: CalibrationConfig,
    holdout_indices: Sequence[int] | None = None,
    method: str | None = None,
) -> dict[str, Any]:
    """用已求解出的 ``E_T_C``（默认最佳方法）评估留出样本。"""
    method_name = str(method or result.best_method).upper()
    item = result.methods.get(method_name)
    if not item or not item.get("valid"):
        raise ValidationError(f"方法 {method_name} 无有效解，无法验证")
    if holdout_indices is None:
        _, holdout_indices = holdout_split(session, cfg)
    E = np.asarray(item["E_T_C"], dtype=np.float64)
    R_EC, t_EC = split_transform(E)
    train_indices = list(result.meta.get("used_indices") or [])
    return evaluate_holdout(
        session, cfg, R_EC, t_EC, train_indices, holdout_indices, method=method_name
    )


def validate_matrix(
    session: Session,
    cfg: CalibrationConfig,
    E_T_C: np.ndarray,
    method: str = "external",
    holdout_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """用外部给定的 ``E_T_C``（如 results/handeye.yaml 里选定的方法）做留出验证。"""
    E = np.asarray(E_T_C, dtype=np.float64)
    if E.shape != (4, 4):
        raise ValidationError(f"E_T_C 应为 4x4，实际 shape={E.shape}")
    R_EC, t_EC = split_transform(E)
    if holdout_indices is None:
        _, holdout_indices = holdout_split(session, cfg)
    train_indices, _ = holdout_split(session, cfg)
    return evaluate_holdout(
        session, cfg, R_EC, t_EC, train_indices, holdout_indices, method=method
    )


def load_matrix_yaml(
    path: str | Path, method: str | None = None
) -> tuple[np.ndarray, str, dict[str, Any]]:
    """从 results/handeye.yaml 读取 4x4 ``E_T_C``（米）。

    返回 (E_T_C_m, method_name, meta)。支持：
    - 标准输出：``methods.<名>.E_T_C_m`` 或 ``E_T_C_mm``，配合 ``best_method``；
    - 直接给 4x4 的 ``E_T_C_m`` / ``E_T_C``（顶层）。
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise ValidationError(f"标定结果文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValidationError(f"标定结果文件格式不正确: {path}")

    def _matrix_from(block: dict[str, Any]) -> np.ndarray | None:
        for key, scale in (("E_T_C_m", 1.0), ("E_T_C", 1.0), ("E_T_C_mm", 0.001)):
            if key in block and block[key] is not None:
                arr = np.asarray(block[key], dtype=np.float64)
                if arr.shape != (4, 4):
                    raise ValidationError(f"{key} 不是 4x4: shape={arr.shape}")
                arr = arr.copy()
                arr[:3, 3] *= scale
                return arr
        return None

    methods = data.get("methods")
    if isinstance(methods, dict) and methods:
        name = str(method or data.get("best_method") or "").upper()
        if name not in methods:
            raise ValidationError(
                f"方法 {name!r} 不在结果文件中（可选 {list(methods)}）"
            )
        block = methods[name] or {}
        if block.get("valid") is False:
            raise ValidationError(f"方法 {name} 标记为无效: {block.get('error', '')}")
        E = _matrix_from(block)
        if E is None:
            raise ValidationError(f"方法 {name} 未找到 4x4 E_T_C 字段")
        return E, name, data.get("meta") or {}
    E = _matrix_from(data)
    if E is None:
        raise ValidationError(f"无法从 {path} 解析 E_T_C（期望 methods.<名>.E_T_C_m 或顶层 E_T_C_m）")
    return E, str(method or data.get("best_method") or "external"), data.get("meta") or {}
