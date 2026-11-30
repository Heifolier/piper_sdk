#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""速度规划与路径采样（``move_pose_smooth`` 的数学支撑，纯函数、无副作用）。

设计要点
--------
1. **速度曲线**：默认五次多项式 ``s(t)=10t³-15t⁴+6t⁵``，在 t=0 与 t=1 处
   速度、加速度均为 0（无 jerk 冲击），也不会出现梯形曲线的加速度突变。
   峰值速度系数 = 1.875（t=0.5 处）。
2. **时长规划**：``T = max(peak_factor·dist/v_max, peak_factor·rot/w_max, T_min)``，
   保证轨迹峰值速度不超过配置上限。
3. **路径采样**：把起点→终点的笛卡尔直线按 ``path_step_mm`` / ``path_step_deg``
   采样成若干中间位姿，供上层做「整条路径」的工作空间 / IK / 关节限位预校验——
   这样平滑运动虽然一步到位，但安全校验粒度仍是原来 10mm 级别。
4. 姿态插值走**最短角**（每轴 wrap 到 ±180°），避免 179°→-179° 绕远路。
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

Pose = tuple[float, float, float, float, float, float]

# 各曲线峰值速度系数（max s'(t)）：quintic 1.875，smoothstep 1.5，linear 1.0
PEAK_FACTOR = {"quintic": 1.875, "smoothstep": 1.5, "linear": 1.0}

DEFAULTS: dict[str, float | str] = {
    "profile": "quintic",
    "max_speed_mm_s": 80.0,
    "max_speed_deg_s": 40.0,
    "min_duration_s": 0.40,
    "path_step_mm": 10.0,
    "path_step_deg": 4.0,
}


def _clamp01(t: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return float(t)


def quintic(t: float) -> float:
    """五次多项式：s(0)=0, s(1)=1, s'(0)=s'(1)=0, s''(0)=s''(1)=0。"""
    x = _clamp01(t)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def smoothstep(t: float) -> float:
    """三次 smoothstep：端点速度为 0，端点是加速度突变（比 quintic 略糙）。"""
    x = _clamp01(t)
    return x * x * (3.0 - 2.0 * x)


def linear(t: float) -> float:
    """线性插值（端点速度不连续，仅用于对比测试）。"""
    return _clamp01(t)


PROFILES: dict[str, Callable[[float], float]] = {
    "quintic": quintic,
    "smoothstep": smoothstep,
    "linear": linear,
}


def get_profile(name: str) -> Callable[[float], float]:
    try:
        return PROFILES[str(name).lower()]
    except KeyError as exc:  # noqa: BLE001
        raise ValueError(f"未知速度曲线 {name!r}（可选 {sorted(PROFILES)}）") from exc


def _shortest_delta_deg(a: float, b: float) -> float:
    """从 a 到 b 的最短角度增量（度，落在 (-180, 180]）。"""
    d = (float(b) - float(a)) % 360.0
    if d > 180.0:
        d -= 360.0
    return d


def pose_distance(start: Sequence[float], end: Sequence[float]) -> tuple[float, float]:
    """返回 (平移距离 mm, 三轴姿态最短增量中的最大绝对值 deg)。"""
    dpos = math.dist(tuple(start[:3]), tuple(end[:3]))
    drot = max(abs(_shortest_delta_deg(start[3 + i], end[3 + i])) for i in range(3))
    return dpos, drot


def plan_duration(
    start: Sequence[float],
    end: Sequence[float],
    *,
    profile: str = "quintic",
    max_speed_mm_s: float = float(DEFAULTS["max_speed_mm_s"]),
    max_speed_deg_s: float = float(DEFAULTS["max_speed_deg_s"]),
    min_duration_s: float = float(DEFAULTS["min_duration_s"]),
) -> float:
    """按峰值速度上限规划轨迹时长（秒）。"""
    factor = PEAK_FACTOR[str(profile).lower()]
    dpos, drot = pose_distance(start, end)
    t_pos = factor * dpos / max(1e-6, float(max_speed_mm_s))
    t_rot = factor * drot / max(1e-6, float(max_speed_deg_s))
    return max(float(min_duration_s), t_pos, t_rot, 0.05)


def interpolate(start: Sequence[float], end: Sequence[float], s: float) -> Pose:
    """按进度 s∈[0,1] 插值位姿（位置线性、姿态走最短角）。"""
    w = _clamp01(s)
    out = []
    for i in range(3):
        out.append(float(start[i]) + (float(end[i]) - float(start[i])) * w)
    for i in range(3):
        a = float(start[3 + i])
        out.append(a + _shortest_delta_deg(a, float(end[3 + i])) * w)
    return (out[0], out[1], out[2], out[3], out[4], out[5])


def sample_path(
    start: Sequence[float],
    end: Sequence[float],
    *,
    step_mm: float = float(DEFAULTS["path_step_mm"]),
    step_deg: float = float(DEFAULTS["path_step_deg"]),
) -> list[Pose]:
    """把起点→终点采样成中间位姿列表（含两端点），供整路径安全预校验。"""
    dpos, drot = pose_distance(start, end)
    n = max(
        1,
        int(math.ceil(dpos / max(1e-6, float(step_mm)))),
        int(math.ceil(drot / max(1e-6, float(step_deg)))),
    )
    return [interpolate(start, end, i / n) for i in range(n + 1)]


__all__ = [
    "Pose",
    "PEAK_FACTOR",
    "DEFAULTS",
    "PROFILES",
    "quintic",
    "smoothstep",
    "linear",
    "get_profile",
    "pose_distance",
    "plan_duration",
    "interpolate",
    "sample_path",
]
