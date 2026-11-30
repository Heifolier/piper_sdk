"""samples.json 字段的宽松解析（角点与末端位姿）。

独立成模块便于测试；session.py 只负责目录结构与装配。
内部统一：平移**米**、角度**弧度**、旋转矩阵 3x3、角点 ``(N,2) float32``。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import SolverConfig
from .transforms import _rot_from_quat_xyzw, rpy_to_matrix, split_transform

_POSE_KEYS = ("end_pose", "ee_pose", "B_T_E", "pose", "tcp_pose")
_POSE_MARKERS = ("x_mm", "translation", "matrix4x4", "rpy_deg", "rx_deg", "quaternion_xyzw")


def _to_float(value: Any) -> float:
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value)
    if isinstance(value, str):
        return float(value.strip())
    raise TypeError(f"无法转成数值: {value!r}")


def resolve_corners_file(rec: dict[str, Any], session_dir: Path) -> Path | None:
    """定位 corners_file（兼容相对 session 根 / keyframes/ / keyframes/corners/）。"""
    rel = rec.get("corners_file") or rec.get("corners_path")
    if not rel:
        return None
    rel_path = Path(str(rel))
    candidates = [
        session_dir / rel_path,
        session_dir / "keyframes" / rel_path,
        session_dir / "keyframes" / "corners" / rel_path.name,
        session_dir / "corners" / rel_path.name,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def parse_corners(rec: dict[str, Any], session_dir: Path, n_expected: int) -> np.ndarray | None:
    """从内联 corners 或 corners_file 读取 (n_expected, 2) 角点；失败返回 None。"""
    data: Any = rec.get("corners")
    if data is None:
        path = resolve_corners_file(rec, session_dir)
        if path is None:
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None
        data = loaded.get("corners") if isinstance(loaded, dict) else loaded
    try:
        arr = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
    if arr.ndim == 1 and arr.size == 2 * n_expected:
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape != (n_expected, 2):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr.astype(np.float32)


def _find_pose_record(rec: dict[str, Any]) -> Any:
    """定位位姿数据：robot.end_pose → rec.end_pose → robot/rec 本身（直接放 x_mm 等）。"""
    robot = rec.get("robot")
    holders: list[dict[str, Any]] = []
    if isinstance(robot, dict):
        holders.append(robot)
    holders.append(rec)
    for holder in holders:
        for key in _POSE_KEYS:
            if holder.get(key) is not None:
                return holder[key]
    for holder in holders:
        if any(k in holder for k in _POSE_MARKERS):
            return holder
    return None


def _vector6_to_Rt(vec: Any, cfg: SolverConfig) -> tuple[np.ndarray, np.ndarray] | None:
    """[x, y, z, rx, ry, rz]（按 cfg 单位）-> (R, t 米)。"""
    try:
        vals = [float(v) for v in np.asarray(vec, dtype=np.float64).reshape(-1)]
    except (TypeError, ValueError):
        return None
    if len(vals) != 6:
        return None
    scale = 0.001 if str(cfg.pose_length_unit).lower() == "mm" else 1.0
    ang = np.pi / 180.0 if str(cfg.pose_angle_unit).lower() == "deg" else 1.0
    t = np.array(vals[:3], dtype=np.float64) * scale
    R = rpy_to_matrix(vals[3] * ang, vals[4] * ang, vals[5] * ang, cfg.rpy_convention)
    return R, t


def _parse_rpy(pose: dict[str, Any], cfg: SolverConfig) -> tuple[np.ndarray, float] | None:
    """解析 RPY（度或弧度的原始值 + 换算系数）；优先显式带 _deg 后缀的键。"""
    deg = np.pi / 180.0
    default_scale = deg if str(cfg.pose_angle_unit).lower() == "deg" else 1.0
    for key in ("rpy_deg", "euler_deg"):
        if pose.get(key) is not None:
            return np.asarray(pose[key], dtype=np.float64).reshape(3), deg
    for key in ("rpy", "rotation_rpy", "euler"):
        if pose.get(key) is not None:
            unit = str(pose.get("angle_unit", "")).lower()
            scale = deg if unit in ("deg", "degree") else 1.0 if unit else default_scale
            return np.asarray(pose[key], dtype=np.float64).reshape(3), scale
    rot = pose.get("rotation")
    if isinstance(rot, dict):
        for key in ("rpy_deg", "rpy", "euler_deg"):
            if rot.get(key) is not None:
                scale = deg if key.endswith("_deg") else default_scale
                return np.asarray(rot[key], dtype=np.float64).reshape(3), scale
    if all(k in pose for k in ("rx_deg", "ry_deg", "rz_deg")):
        return np.array([_to_float(pose[k]) for k in ("rx_deg", "ry_deg", "rz_deg")]), deg
    if all(k in pose for k in ("rx", "ry", "rz")):
        return np.array([_to_float(pose[k]) for k in ("rx", "ry", "rz")]), default_scale
    return None


def _parse_translation(pose: dict[str, Any], cfg: SolverConfig) -> np.ndarray | None:
    """解析平移，统一返回米。"""
    if pose.get("translation") is not None:
        unit = str(pose.get("translation_unit") or cfg.pose_length_unit).lower()
        return np.asarray(pose["translation"], dtype=np.float64).reshape(3) * (
            0.001 if unit == "mm" else 1.0
        )
    if all(k in pose for k in ("x_mm", "y_mm", "z_mm")):
        return np.array([_to_float(pose[k]) for k in ("x_mm", "y_mm", "z_mm")]) * 0.001
    if all(k in pose for k in ("x", "y", "z")):
        scale = 0.001 if str(cfg.pose_length_unit).lower() == "mm" else 1.0
        return np.array([_to_float(pose[k]) for k in ("x", "y", "z")]) * scale
    return None


def parse_end_pose(rec: dict[str, Any], cfg: SolverConfig) -> tuple[np.ndarray, np.ndarray] | None:
    """宽松解析 ``B_T_E``（末端在基座系位姿），失败返回 None。

    支持形式：
    1. 6 元组 ``[x, y, z, rx, ry, rz]``（单位由 config 决定）；
    2. 字典 ``{x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg}``（或 x/y/z + rx/ry/rz）；
    3. 字典 ``{translation: [...], rotation: {rpy_deg: [...]}}`` 或 ``{translation, rpy_deg}``；
    4. 4x4 齐次矩阵（``matrix4x4`` / ``matrix`` / ``T`` / 嵌套列表）；
    5. 四元数字典 ``{translation, quaternion_xyzw}``。
    字典中带 ``_mm`` / ``_deg`` 后缀的键按显式单位处理，否则按 config 单位。
    """
    pose = _find_pose_record(rec)
    if pose is None:
        return None
    if isinstance(pose, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(pose, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if arr.shape == (4, 4):
            return split_transform(arr)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr.reshape(-1)
        if arr.size == 6:
            return _vector6_to_Rt(arr, cfg)
        if arr.size == 2:  # [[R 3x3], [t 3]]
            try:
                R = np.asarray(pose[0], dtype=np.float64)
                t = np.asarray(pose[1], dtype=np.float64).reshape(3)
            except (TypeError, ValueError, IndexError):
                return None
            if R.shape == (3, 3):
                scale = 0.001 if str(cfg.pose_length_unit).lower() == "mm" else 1.0
                return R, t * scale
        return None

    if not isinstance(pose, dict):
        return None
    for key in ("matrix4x4", "matrix", "transform"):
        if pose.get(key) is not None:
            try:
                arr = np.asarray(pose[key], dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if arr.shape == (4, 4):
                return split_transform(arr)
    t = _parse_translation(pose, cfg)
    if t is None:
        return None
    rpy_info = _parse_rpy(pose, cfg)
    if rpy_info is not None:
        rpy, scale = rpy_info
        R = rpy_to_matrix(
            float(rpy[0]) * scale,
            float(rpy[1]) * scale,
            float(rpy[2]) * scale,
            cfg.rpy_convention,
        )
        return R, t
    for key in ("quaternion_xyzw", "quat_xyzw", "quaternion"):
        if pose.get(key) is not None:
            q = np.asarray(pose[key], dtype=np.float64).reshape(4)
            return _rot_from_quat_xyzw(q), t
    return None


def parse_robot_info(rec: dict[str, Any]) -> tuple[tuple[float, ...] | None, float | None]:
    """读取关节角（度，可选）与同步误差 sync_dt_ms（可选）。"""
    robot = rec.get("robot")
    if not isinstance(robot, dict):
        robot = rec
    joints_t: tuple[float, ...] | None = None
    joints = robot.get("joints_deg")
    if isinstance(joints, (list, tuple)) and len(joints) >= 3:
        try:
            joints_t = tuple(float(v) for v in joints)
        except (TypeError, ValueError):
            joints_t = None
    sync = rec.get("sync_dt_ms")
    sync_f = float(sync) if isinstance(sync, (int, float)) else None
    return joints_t, sync_f
