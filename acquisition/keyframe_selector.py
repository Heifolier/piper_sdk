"""关键帧自动筛选（CONTRACT 第 3 节 keyframes/ 输出）。

打分维度（全部可在 configs/collect.yaml 配置）：
1. 角点完整性：必须 70/70（findChessboardCornersSB）
2. 清晰度：Laplacian 方差阈值，排除运动模糊
3. 机械臂静止性：在线 arm.is_steady() / 离线用位姿+关节抖动
4. 时间同步误差：|image.host_ns - robot.host_ns| <= 阈值（默认 30 ms）
5. 位置多样性：末端位置最小间距 + 贪心最远点
6. 姿态多样性：旋转轴分布（绕多轴变化）
7. 图像覆盖：棋盘中心落在画面不同网格
8. 距离多样性：棋盘到相机距离（PnP）
9. 重复性抑制：图像签名相似度 + 位姿相近去重

用法：
    python3 -m acquisition.keyframe_selector --session data/sessions/session_x [--config configs/collect.yaml]
    python3 -m acquisition.keyframe_selector --selftest
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import cv2
import numpy as np
import yaml

from acquisition.geometry import (
    axis_angle_between,
    pose_translation_distance_mm,
    rpy_deg_to_matrix,
    rotation_angle_deg,
    rotation_vector_from_rpy,
)
from acquisition.quality import (
    BOARD_COLS,
    BOARD_ROWS,
    SQUARE_M,
    board_distance_mm,
    combine_total,
    coverage_cell,
    detect_corners,
    image_signature,
    resolve_image_path,
    sharpness,
    signature_similarity,
    static_quality,
)
from acquisition.session_io import load_intrinsics, read_rgb_index, write_keyframes
from acquisition.synchronizer import Synchronizer

if TYPE_CHECKING:
    from drivers.piper_robot import RobotState


# ---------------------------------------------------------------------------
# 默认配置（与 configs/collect.yaml 的 keyframes 段一致）
# ---------------------------------------------------------------------------
DEFAULT_CONFIG: dict = {
    "board": {"cols": BOARD_COLS, "rows": BOARD_ROWS, "square_m": SQUARE_M},
    "keyframes": {
        "target_min": 25,
        "target_max": 40,
        "min_corners": 70,
        "lap_var_min": 60.0,
        "sync_dt_ms_max": 30.0,
        "steady": {"window_s": 0.3, "joint_tol_deg": 0.15,
                   "pose_tol_mm": 0.5, "pose_tol_deg": 0.2},
        "position": {"min_dist_mm": 15.0, "ref_spread_mm": 50.0},
        "orientation": {"ref_axis_deg": 20.0, "min_axis_deg": 5.0},
        "coverage": {"grid": 3},
        "distance": {"ref_mm": 80.0},
        "duplicate": {"image_similarity_max": 0.985,
                      "pose_min_mm": 8.0, "pose_min_deg": 4.0},
        "weights": {"corners": 1.0, "sharpness": 0.7, "steady": 1.0, "sync": 0.7,
                    "position": 1.0, "orientation": 1.0, "coverage": 0.8,
                    "distance": 0.8, "repeat": 1.0},
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """递归合并字典（override 优先），返回新字典。"""
    result = {key: (dict(value) if isinstance(value, dict) else value) for key, value in base.items()}
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None = None) -> dict:
    """加载配置：DEFAULT_CONFIG 为底，YAML 覆盖。"""
    cfg = _deep_merge(DEFAULT_CONFIG, {})
    if path is None:
        default_path = Path(__file__).resolve().parents[1] / "configs" / "collect.yaml"
        path = default_path if default_path.exists() else None
    if path is not None:
        with open(path, encoding="utf-8") as handle:
            user_cfg = yaml.safe_load(handle) or {}
        cfg = _deep_merge(cfg, user_cfg)
    return cfg


# ---------------------------------------------------------------------------
# 候选帧
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    """一帧通过静态门槛的候选关键帧（含多样性评分上下文）。"""

    seq: int
    host_ns: int
    image_path: Path
    corners: np.ndarray
    robot: "RobotState"
    sync_dt_ms: float
    quality: dict
    distance_mm: float
    position_mm: tuple[float, float, float]
    rot_mat: np.ndarray
    axis: np.ndarray
    centroid: tuple[float, float]   # 棋盘角点质心的像素坐标
    frame_size: tuple[int, int]     # 原始画面尺寸 (w, h)
    cell: int
    signature: np.ndarray
    selected: bool = False



@dataclass
class SelectionResult:
    """筛选结果与统计信息。"""

    session_dir: Path
    selected: list[Candidate] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 构建候选 + 筛选
# ---------------------------------------------------------------------------
def build_candidate(seq: int, host_ns: int, image_path: Path, bgr: np.ndarray,
                    corners: np.ndarray, robot: "RobotState", sync_dt_ms: float,
                    steady: bool, config: dict) -> Candidate | None:
    """按静态门槛评估一帧；不通过返回 None，通过返回 Candidate。"""
    kf = config["keyframes"]
    board = config["board"]
    size = (int(board["cols"]), int(board["rows"]))
    lap_var = sharpness(bgr, corners)
    quality = static_quality(
        int(corners.shape[0]), lap_var, steady, sync_dt_ms,
        required=int(board["cols"]) * int(board["rows"]),
        lap_var_min=float(kf["lap_var_min"]),
        sync_dt_ms_max=float(kf["sync_dt_ms_max"]),
    )
    return Candidate(
        seq=int(seq),
        host_ns=int(host_ns),
        image_path=image_path,
        corners=np.asarray(corners, dtype=np.float32).reshape(-1, 2),
        robot=robot,
        sync_dt_ms=float(sync_dt_ms),
        quality=quality,
        distance_mm=0.0,  # 由调用方填充（需要内参）
        position_mm=(float(robot.x_mm), float(robot.y_mm), float(robot.z_mm)),
        rot_mat=rpy_deg_to_matrix(robot.rx_deg, robot.ry_deg, robot.rz_deg),
        axis=rotation_vector_from_rpy(robot.rx_deg, robot.ry_deg, robot.rz_deg),
        centroid=(float(np.mean(corners[:, 0])), float(np.mean(corners[:, 1]))),
        frame_size=(int(bgr.shape[1]), int(bgr.shape[0])),
        cell=coverage_cell(corners, bgr.shape, int(kf["coverage"]["grid"])),
        signature=image_signature(bgr),
    )


def assign_coverage_cells(candidates: Sequence[Candidate], grid: int) -> None:
    """按整个 session 的棋盘质心分布重新划分图像覆盖分区。

    棋盘物理尺寸较大时，质心无法到达画面边缘，绝对 3x3 分区会退化成单一分区；
    因此对跨度足够（>= 画面 15%）的轴做相对归一化分区，跨度不足的轴固定中间分区。
    """
    if not candidates:
        return
    xs = np.array([cand.centroid[0] for cand in candidates], dtype=np.float64)
    ys = np.array([cand.centroid[1] for cand in candidates], dtype=np.float64)
    width = max(int(cand.frame_size[0]) for cand in candidates)
    height = max(int(cand.frame_size[1]) for cand in candidates)
    span_x, span_y = float(np.ptp(xs)), float(np.ptp(ys))
    use_x = span_x >= 0.15 * width
    use_y = span_y >= 0.15 * height
    center = grid // 2
    for cand in candidates:
        if use_x:
            col = int(np.clip((cand.centroid[0] - xs.min()) / max(span_x, 1e-6) * grid,
                              0, grid - 1))
        else:
            col = center
        if use_y:
            row = int(np.clip((cand.centroid[1] - ys.min()) / max(span_y, 1e-6) * grid,
                              0, grid - 1))
        else:
            row = center
        cand.cell = row * grid + col


def _diversity_scores(cand: Candidate, selected: Sequence[Candidate], kf: dict) -> dict:
    """计算与“已选集合”相关的多样性分项分（[0,1]，越大越好）。"""
    if not selected:
        # 首帧没有“已选集合”可比较，各多样性分项取中性满分
        return {"position": 1.0, "orientation": 1.0, "coverage": 1.0,
                "distance": 1.0, "repeat": 1.0}
    min_pos = min(pose_translation_distance_mm(cand.position_mm, other.position_mm)
                  for other in selected)
    ref_spread = max(float(kf["position"]["ref_spread_mm"]), 1e-6)
    min_axis = min(axis_angle_between(cand.axis, other.axis) for other in selected)
    ref_axis = max(float(kf["orientation"]["ref_axis_deg"]), 1e-6)
    min_dist = min(abs(cand.distance_mm - other.distance_mm) for other in selected)
    ref_dist = max(float(kf["distance"]["ref_mm"]), 1e-6)
    max_sim = max(signature_similarity(cand.signature, other.signature) for other in selected)
    cells = {other.cell for other in selected} | {cand.cell}
    total_cells = max(int(kf["coverage"]["grid"]) ** 2, 1)
    return {
        "position": round(min(1.0, min_pos / ref_spread), 4),
        "orientation": round(min(1.0, min_axis / ref_axis), 4),
        "coverage": round(len(cells) / total_cells, 4),
        "distance": round(min(1.0, min_dist / ref_dist), 4),
        "repeat": round(float(np.clip(1.0 - max_sim, 0.0, 1.0)), 4),
    }


def _blocked_by_diversity(cand: Candidate, selected: Sequence[Candidate], kf: dict,
                          pos_scale: float, axis_scale: float, sim_max: float,
                          pose_scale: float) -> bool:
    """硬性多样性约束：位置/姿态最小间距、图像与位姿去重。"""
    if not selected:
        return False
    dup = kf["duplicate"]
    min_pos = min(pose_translation_distance_mm(cand.position_mm, other.position_mm)
                  for other in selected)
    if min_pos < float(kf["position"]["min_dist_mm"]) * pos_scale:
        return True
    min_axis = min(axis_angle_between(cand.axis, other.axis) for other in selected)
    if min_axis < float(kf["orientation"]["min_axis_deg"]) * axis_scale:
        return True
    for other in selected:
        if signature_similarity(cand.signature, other.signature) > sim_max:
            return True
        close_pos = pose_translation_distance_mm(cand.position_mm, other.position_mm) \
            < float(dup["pose_min_mm"]) * pose_scale
        close_rot = rotation_angle_deg(cand.rot_mat, other.rot_mat) \
            < float(dup["pose_min_deg"]) * pose_scale
        if close_pos and close_rot:
            return True
    return False


def select_candidates(candidates: Iterable[Candidate], config: dict) -> tuple[list[Candidate], dict]:
    """贪心 + 多轮松弛的多样性筛选，返回 (selected, stats)。"""
    kf = config["keyframes"]
    target_min = int(kf["target_min"])
    target_max = int(kf["target_max"])
    dup_sim_max = float(kf["duplicate"]["image_similarity_max"])
    # 候选按静态质量排序：清晰度 + 同步 + 静止（静止已硬过滤，恒为 1）
    ordered = sorted(
        candidates,
        key=lambda item: (item.quality["sharpness"] + item.quality["sync"]),
        reverse=True,
    )
    selected: list[Candidate] = []
    rounds = [
        (1.0, 1.0, dup_sim_max, 1.0),                        # 严格
        (0.55, 0.55, min(0.999, dup_sim_max + 0.01), 0.55),  # 轻度松弛
        (0.0, 0.0, 0.9995, 0.25),                            # 仅保留去重，尽量凑够数量
    ]
    for pos_scale, axis_scale, sim_max, pose_scale in rounds:
        for cand in ordered:
            if len(selected) >= target_max:
                break
            if cand.selected:
                continue
            if _blocked_by_diversity(cand, selected, kf, pos_scale, axis_scale,
                                     sim_max, pose_scale):
                continue
            cand.quality.update(_diversity_scores(cand, selected, kf))
            cand.quality["total"] = combine_total(cand.quality, kf["weights"])
            cand.selected = True
            selected.append(cand)
        if len(selected) >= target_max:
            break
    stats = {
        "target_min": target_min,
        "target_max": target_max,
        "selected": len(selected),
        "reached_target": target_min <= len(selected) <= target_max,
    }
    return selected, stats


# ---------------------------------------------------------------------------
# 离线筛选主流程
# ---------------------------------------------------------------------------
def select_from_session(session_dir: str | Path, config: dict | None = None,
                        corner_cache: dict[int, tuple[bool, np.ndarray | None, dict]] | None = None,
                        save: bool = True, verbose: bool = True) -> SelectionResult:
    """对已有 session 做关键帧筛选；save=True 时重写 keyframes/ 目录。"""
    session = Path(session_dir)
    cfg = config if config is not None else load_config()
    kf = cfg["keyframes"]
    board = cfg["board"]
    size = (int(board["cols"]), int(board["rows"]))
    square_m = float(board["square_m"])
    required = size[0] * size[1]
    intrinsics = load_intrinsics(session)

    frames = read_rgb_index(session)
    sync = Synchronizer.from_session(session, max_dt_ms=float(kf["sync_dt_ms_max"]), history_s=None)
    steady_cfg = kf["steady"]
    candidates: list[Candidate] = []
    stats: dict = {
        "frames": len(frames),
        "rejected_corners": 0,
        "rejected_sharpness": 0,
        "rejected_sync": 0,
        "rejected_steady": 0,
        "candidates": 0,
    }
    cache = corner_cache or {}
    for record in frames:
        image_path = resolve_image_path(session, record.filename)
        cached = cache.get(record.seq)
        bgr = None
        if cached is not None and cached[0]:
            ok, corners, _meta = cached
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        else:
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            stats["rejected_corners"] += 1
            continue
        if cached is None or not cached[0]:
            ok, corners, _meta = detect_corners(bgr, size)
        if not ok or corners is None or corners.shape[0] < int(kf["min_corners"]):
            stats["rejected_corners"] += 1
            continue
        lap_var = sharpness(bgr, corners)
        if lap_var < float(kf["lap_var_min"]):
            stats["rejected_sharpness"] += 1
            continue
        sync_result = sync.sync(record.host_ns)
        if not sync_result.ok or sync_result.state is None:
            stats["rejected_sync"] += 1
            continue
        steady = sync.is_steady(
            record.host_ns,
            window_s=float(steady_cfg["window_s"]),
            joint_tol_deg=float(steady_cfg["joint_tol_deg"]),
            pose_tol_mm=float(steady_cfg["pose_tol_mm"]),
            pose_tol_deg=float(steady_cfg["pose_tol_deg"]),
        )
        if not steady:
            stats["rejected_steady"] += 1
            continue
        cand = build_candidate(record.seq, record.host_ns, image_path, bgr, corners,
                               sync_result.state, sync_result.dt_ms, steady, cfg)
        if cand is None:
            continue
        cand.distance_mm = _distance_for(cand.corners, intrinsics, size, square_m)
        candidates.append(cand)
    stats["candidates"] = len(candidates)
    assign_coverage_cells(candidates, int(kf["coverage"]["grid"]))

    selected, select_stats = select_candidates(candidates, cfg)
    stats.update({key: value for key, value in select_stats.items() if key not in stats})
    stats.update(_summary(selected, cfg))
    result = SelectionResult(session_dir=session, selected=selected, stats=stats)

    if save and selected:
        write_keyframes(selected, session, cfg)
        stats["written"] = len(selected)
    if verbose:
        _print_summary(stats)
    return result


def _distance_for(corners: np.ndarray, intrinsics, size: tuple[int, int],
                  square_m: float) -> float:
    value = board_distance_mm(corners, intrinsics, size, square_m)
    return 0.0 if value is None else float(value)


def _summary(selected: Sequence[Candidate], config: dict) -> dict:
    """筛选结果的多样性统计（用于报告/验收）。"""
    if len(selected) < 2:
        return {"position_spread_mm": 0.0, "axis_spread_deg": 0.0,
                "distance_range_mm": 0.0, "coverage_cells": len({c.cell for c in selected}),
                "sync_dt_max_ms": max((c.sync_dt_ms for c in selected), default=0.0),
                "lap_var_min": min((c.quality["lap_var"] for c in selected), default=0.0)}
    positions = [c.position_mm for c in selected]
    max_pos = max(pose_translation_distance_mm(a, b) for a in positions for b in positions)
    axes = [c.axis for c in selected]
    max_axis = max(axis_angle_between(a, b) for a in axes for b in axes)
    distances = [c.distance_mm for c in selected]
    return {
        "position_spread_mm": round(max_pos, 2),
        "axis_spread_deg": round(max_axis, 2),
        "distance_range_mm": round(max(distances) - min(distances), 2),
        "coverage_cells": len({c.cell for c in selected}),
        "sync_dt_max_ms": round(max(c.sync_dt_ms for c in selected), 3),
        "lap_var_min": round(min(c.quality["lap_var"] for c in selected), 2),
    }


def _print_summary(stats: dict) -> None:
    """打印筛选统计。"""
    print("[keyframe_selector] " + " ".join(
        f"{key}={value}" for key, value in stats.items()))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="关键帧自动筛选（PiPER 手眼标定）")
    parser.add_argument("--session", type=str, default=None, help="session 目录")
    parser.add_argument("--config", type=str, default=None, help="配置文件（默认 configs/collect.yaml）")
    parser.add_argument("--selftest", action="store_true", help="用合成数据自检筛选逻辑（不依赖硬件）")
    parser.add_argument("--keep-temp", action="store_true", help="自检时保留临时 session 目录")
    parser.add_argument("--dry-run", action="store_true", help="只算不写 keyframes/")
    args = parser.parse_args(argv)

    if args.selftest:
        from acquisition.selftest import run_selftest

        return run_selftest(keep_temp=args.keep_temp)
    if not args.session:
        parser.error("需要 --session 或 --selftest")
    config = load_config(args.config)
    session = Path(args.session)
    if not session.exists():
        print(f"[keyframe_selector] session 不存在: {session}", file=sys.stderr)
        return 2
    result = select_from_session(session, config=config, save=not args.dry_run)
    if not result.selected:
        print("[keyframe_selector] 未筛选出任何关键帧（检查录制/静止/清晰度阈值）", file=sys.stderr)
        return 1
    if len(result.selected) < int(config["keyframes"]["target_min"]):
        print(f"[keyframe_selector] 警告: 关键帧 {len(result.selected)} 组，少于目标下限 "
              f"{config['keyframes']['target_min']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
