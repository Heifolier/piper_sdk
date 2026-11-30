"""session 读取：相机内参、标定板参数、keyframes/samples.json。

数据格式见 docs/CONTRACT.md 第 3 节。字段级的宽松解析在 :mod:`calibration.pose_io`，
本模块负责目录结构、内参、板参数与样本装配。

内部统一：平移**米**、角度**弧度**、旋转矩阵 3x3。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import chessboard
from .config import BoardConfig, CalibrationConfig, ConfigError, load_config
from .pose_io import parse_corners, parse_end_pose, parse_robot_info


class SessionError(RuntimeError):
    """session 数据缺失/格式错误（带明确字段提示）。"""


# ----------------------------------------------------------------------------
# 相机内参
# ----------------------------------------------------------------------------
@dataclass
class Intrinsics:
    width: int = 0
    height: int = 0
    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    distortion_model: str = "None"
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)

    def as_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "distortion_model": self.distortion_model,
            "k1": self.k1,
            "k2": self.k2,
            "p1": self.p1,
            "p2": self.p2,
            "k3": self.k3,
        }


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if isinstance(value, (int, float, np.floating, np.integer)):
            return float(value)
        if isinstance(value, str):
            return float(value.strip())
    except (TypeError, ValueError):
        return default
    return default


def _load_intrinsics(session_dir: Path) -> Intrinsics:
    """优先 camera_intrinsics.yaml，回退 metadata.json 的 camera.intrinsics。"""
    raw: dict[str, Any] = {}
    yml_path = session_dir / "camera_intrinsics.yaml"
    if yml_path.exists():
        try:
            with open(yml_path, "r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        except yaml.YAMLError as exc:
            raise SessionError(f"内参 YAML 解析失败: {yml_path}: {exc}") from exc
    if not raw:
        meta_path = session_dir / "metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh) or {}
            except json.JSONDecodeError as exc:
                raise SessionError(f"metadata.json 解析失败: {meta_path}: {exc}") from exc
            raw = (meta.get("camera") or {}).get("intrinsics") or {}
    if not isinstance(raw, dict) or not raw:
        raise SessionError(
            f"session 缺少相机内参：请提供 {yml_path}（字段 width,height,fx,fy,cx,cy,"
            "distortion_model,k1,k2,p1,p2,k3）或 metadata.json 的 camera.intrinsics"
        )
    missing = [k for k in ("fx", "fy", "cx", "cy") if raw.get(k) is None]
    if missing:
        raise SessionError(f"相机内参缺少字段 {missing}（来自 {session_dir}）")
    return Intrinsics(
        width=int(_to_float(raw.get("width"), 0.0)),
        height=int(_to_float(raw.get("height"), 0.0)),
        fx=_to_float(raw.get("fx")),
        fy=_to_float(raw.get("fy")),
        cx=_to_float(raw.get("cx")),
        cy=_to_float(raw.get("cy")),
        distortion_model=str(raw.get("distortion_model") or "None"),
        k1=_to_float(raw.get("k1")),
        k2=_to_float(raw.get("k2")),
        p1=_to_float(raw.get("p1")),
        p2=_to_float(raw.get("p2")),
        k3=_to_float(raw.get("k3")),
    )


# ----------------------------------------------------------------------------
# 样本 / session
# ----------------------------------------------------------------------------
@dataclass
class Sample:
    """关键帧样本：角点 + 末端在基座系的位姿 ``B_T_E``。"""

    index: int
    sample_id: str
    seq: Any
    corners: np.ndarray  # (N,2) float32，顺序与 object_points 行优先一致
    R_BE: np.ndarray  # B_T_E 旋转
    t_BE: np.ndarray  # B_T_E 平移（米）
    image: str = ""
    joints_deg: tuple[float, ...] | None = None
    sync_dt_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def T_BE(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R_BE
        T[:3, 3] = self.t_BE
        return T


@dataclass
class Session:
    path: Path
    intrinsics: Intrinsics
    samples: list[Sample]
    board: BoardConfig
    warnings: list[str] = field(default_factory=list)

    @property
    def object_points(self) -> np.ndarray:
        return chessboard.object_points(self.board.square_m, self.board.size)


def _session_board(session_path: Path, cfg: CalibrationConfig) -> BoardConfig:
    """标定板参数：config 默认值，session metadata.json 可覆盖。"""
    board = BoardConfig(
        cols=int(cfg.board.cols), rows=int(cfg.board.rows), square_m=float(cfg.board.square_m)
    )
    meta_path = session_path / "metadata.json"
    if not meta_path.exists():
        return board
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh) or {}
        meta_board = meta.get("board") or {}
        if meta_board.get("cols") is not None:
            board.cols = int(meta_board["cols"])
        if meta_board.get("rows") is not None:
            board.rows = int(meta_board["rows"])
        if meta_board.get("square_m") is not None:
            board.square_m = float(meta_board["square_m"])
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return board


def load_session(session_dir: str | Path, config: CalibrationConfig | None = None) -> Session:
    """读取 session 目录，返回 :class:`Session`。

    必需：``camera_intrinsics.yaml``（或 metadata.json 内参）与
    ``keyframes/samples.json``。样本级字段缺失会被跳过并记入 ``Session.warnings``；
    有效样本不足 ``solver.min_samples`` 时抛 :class:`SessionError` 并列出问题样本。
    """
    try:
        cfg = config or load_config()
    except ConfigError as exc:
        raise SessionError(str(exc)) from exc
    session_path = Path(session_dir).expanduser().resolve()
    if not session_path.exists():
        raise SessionError(f"session 目录不存在: {session_path}")
    samples_path = session_path / "keyframes" / "samples.json"
    if not samples_path.exists():
        alt = session_path / "samples.json"
        if alt.exists():
            samples_path = alt
        else:
            raise SessionError(
                f"找不到样本文件: {session_path / 'keyframes' / 'samples.json'}"
                "（格式见 docs/CONTRACT.md 第 3 节）"
            )
    intrinsics = _load_intrinsics(session_path)
    board = _session_board(session_path, cfg)

    try:
        with open(samples_path, "r", encoding="utf-8") as fh:
            raw_samples = json.load(fh)
    except json.JSONDecodeError as exc:
        raise SessionError(f"samples.json 解析失败: {samples_path}: {exc}") from exc
    if isinstance(raw_samples, dict):
        raw_samples = raw_samples.get("samples") or raw_samples.get("keyframes") or []
    if not isinstance(raw_samples, list):
        raise SessionError(f"samples.json 顶层应为列表（或含 samples 键的映射）: {samples_path}")

    n_expected = board.cols * board.rows
    samples: list[Sample] = []
    problems: list[str] = []
    for idx, rec in enumerate(raw_samples):
        if not isinstance(rec, dict):
            problems.append(f"#{idx}: 不是对象")
            continue
        corners = parse_corners(rec, session_path, n_expected)
        pose = parse_end_pose(rec, cfg.solver)
        seq = rec.get("seq", idx)
        image = str(rec.get("image") or rec.get("filename") or "")
        if corners is None:
            problems.append(f"#{idx}(seq={seq}): 缺少/无法解析角点（corners 或 corners_file）")
            continue
        if pose is None:
            problems.append(
                f"#{idx}(seq={seq}): 缺少/无法解析末端位姿 B_T_E"
                "（robot.end_pose 或 end_pose；需 x_mm/y_mm/z_mm + rx_deg/ry_deg/rz_deg）"
            )
            continue
        joints, sync = parse_robot_info(rec)
        samples.append(
            Sample(
                index=idx,
                sample_id=str(rec.get("id") or rec.get("sample_id") or f"seq{seq}"),
                seq=seq,
                corners=corners,
                R_BE=pose[0],
                t_BE=pose[1],
                image=image,
                joints_deg=joints,
                sync_dt_ms=sync,
                raw=rec,
            )
        )

    min_samples = max(3, int(cfg.solver.min_samples))
    warnings = [f"跳过无效样本 {msg}" for msg in problems]
    if len(samples) < min_samples:
        detail = "\n".join(f"  - {msg}" for msg in problems[:10]) or "  （无有效样本）"
        raise SessionError(
            f"有效样本仅 {len(samples)} 个（至少需要 {min_samples} 个）。问题样本：\n{detail}\n"
            "请检查 keyframes/samples.json 的字段（见 docs/CONTRACT.md 第 3 节）。"
        )
    return Session(
        path=session_path,
        intrinsics=intrinsics,
        samples=samples,
        board=board,
        warnings=warnings,
    )


def load_intrinsics_only(session_dir: str | Path) -> Intrinsics:
    """只读取内参（validate 等轻量场景使用）。"""
    return _load_intrinsics(Path(session_dir).expanduser().resolve())
