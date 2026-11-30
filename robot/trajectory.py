#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""连续轨迹规划（圆角过渡 + 速度前瞻），解决"每个目标点都停一次"的问题。

问题背景
--------
位置伺服一次给一个目标：固件必然做「加速→匀速→减速→停住」。一串途经点就变成
一串"走走停停"。要彻底消除，必须把它当成**一条连续轨迹**来规划：

1. **路径几何**：途经点之间直线连接，在非停靠点做二次贝塞尔圆角（默认 25mm），
   使路径切线连续（C1），不再 90°/180° 硬拐；
2. **速度规划**：沿路径弧长做一次**前向-后向限速扫描**（time-optimal path
   parameterization 的简化版）：
   - 前向：v[i] ≤ sqrt(v[i-1]² + 2·a·ds)
   - 后向：v[i] ≤ sqrt(v[i+1]² + 2·a·ds)
   - 曲率限制：v[i] ≤ sqrt(a_lat / κ)（圆角处自动降速而不是停住）
   - 停靠点：v = 0
   得到每一点的允许速度，再积分出时间轴 t(s)。
3. **执行**：按 100Hz 用 t→pose 采样下发，配合自适应跟随（落后就放慢时间推进），
   于是机械臂全程连续运动，只在指定停靠点停稳。

对外只暴露两个函数：:func:`plan_trajectory` 和 :class:`TrajectoryPlan`。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

Pose = tuple[float, float, float, float, float, float]


# --------------------------------------------------------------------------- #
# 基础几何
# --------------------------------------------------------------------------- #
def _xyz(p: Sequence[float]) -> np.ndarray:
    return np.array([float(p[0]), float(p[1]), float(p[2])], dtype=float)


def _shortest_delta_deg(a: float, b: float) -> float:
    d = (float(b) - float(a)) % 360.0
    return d - 360.0 if d > 180.0 else d


def _lerp_pose(a: Sequence[float], b: Sequence[float], w: float) -> Pose:
    out = [float(a[i]) + (float(b[i]) - float(a[i])) * w for i in range(3)]
    out += [float(a[3 + i]) + _shortest_delta_deg(a[3 + i], b[3 + i]) * w for i in range(3)]
    return (out[0], out[1], out[2], out[3], out[4], out[5])


def _quad_bezier(p0, p1, p2, w: float) -> np.ndarray:
    """二次贝塞尔（p1 为控制点）。"""
    u = 1.0 - w
    return u * u * p0 + 2.0 * u * w * p1 + w * w * p2


# --------------------------------------------------------------------------- #
# 路径构建：直线 + 圆角
# --------------------------------------------------------------------------- #
@dataclass
class Waypoint:
    """途经点。

    ``stop=True`` 表示必须精确停在此处（抓取/放置）；否则做圆角过渡不停。
    """

    pose: Pose
    stop: bool = False
    label: str = ""


def build_path(waypoints: Sequence[Waypoint], *, blend_mm: float = 25.0,
               step_mm: float = 2.0) -> tuple[list[Pose], list[float], list[int]]:
    """把途经点展开成稠密路径（直线 + 圆角贝塞尔）。

    返回 ``(poses, s_mm, stop_idx)``：位姿列表、累计弧长、必须停靠的采样下标。

    圆角规则：对内部**非停靠**点 P_k，取 d_k = min(blend_mm, 0.45·|P_kP_{k-1}|,
    0.45·|P_kP_{k+1}|)，在 A=P_k-d_k·u_in 与 B=P_k+d_k·u_out 之间用二次贝塞尔
    （控制点=P_k）过渡，使路径切线连续。姿态沿 A→B 线性过渡。
    """
    wps = [Waypoint(tuple(float(v) for v in w.pose), w.stop, w.label) for w in waypoints]
    if len(wps) < 2:
        raise ValueError("至少需要 2 个途经点")
    n_wp = len(wps)
    xyz = [_xyz(w.pose) for w in wps]

    def _seg_len(a: int, b: int) -> float:
        return float(np.linalg.norm(xyz[b] - xyz[a]))

    # 每个内部非停靠点的圆角半径
    d = [0.0] * n_wp
    for k in range(1, n_wp - 1):
        if wps[k].stop:
            continue
        d[k] = min(blend_mm, 0.45 * _seg_len(k - 1, k), 0.45 * _seg_len(k, k + 1))

    poses: list[Pose] = []
    s_list: list[float] = []
    stop_idx: list[int] = []
    acc_s = 0.0

    def _push(pose: Sequence[float], is_stop: bool = False) -> None:
        nonlocal acc_s
        p = (float(pose[0]), float(pose[1]), float(pose[2]),
             float(pose[3]), float(pose[4]), float(pose[5]))
        if poses:
            acc_s += math.dist(poses[-1][:3], p[:3])
        if is_stop:
            stop_idx.append(len(poses))
        poses.append(p)
        s_list.append(acc_s)

    def _straight(a_pose, b_pose, *, is_stop: bool) -> None:
        """从 a_pose 直线插值到 b_pose（含端点，a 已在列表里时不重复加）。"""
        length = math.dist(a_pose[:3], b_pose[:3])
        if length < 1e-9:
            if is_stop:
                _push(b_pose, True)
            return
        n = max(1, int(math.ceil(length / step_mm)))
        for i in range(1, n + 1):
            _push(_lerp_pose(a_pose, b_pose, i / n), is_stop=(is_stop and i == n))

    _push(wps[0].pose, wps[0].stop)
    cur_pose = wps[0].pose

    for k in range(1, n_wp):
        p_prev, p_cur = wps[k - 1].pose, wps[k].pose
        radius = d[k]
        if radius < 1.0:
            _straight(cur_pose, p_cur, is_stop=wps[k].stop)
            cur_pose = p_cur
            continue
        # 本段方向
        u_in = (xyz[k] - xyz[k - 1]) / _seg_len(k - 1, k)
        u_out = (xyz[k + 1] - xyz[k]) / _seg_len(k, k + 1)
        A = xyz[k] - u_in * radius
        B = xyz[k] + u_out * radius
        # 姿态：整段从 p_prev.rpy → p_cur.rpy，A 处对应比例 wA
        seg_total = _seg_len(k - 1, k)
        wA = max(0.0, (seg_total - radius) / seg_total)
        pose_A = _lerp_pose(p_prev, p_cur, wA)
        pose_B_start = _lerp_pose(p_cur, p_prev, -(radius / max(_seg_len(k, k + 1), 1e-9)))
        # 直线到 A（姿态按整体进度插值）
        len_a = math.dist(cur_pose[:3], A)
        if len_a > 1e-9:
            n = max(1, int(math.ceil(len_a / step_mm)))
            for i in range(1, n + 1):
                w = i / n
                xyz_i = np.asarray(cur_pose[:3]) + (A - np.asarray(cur_pose[:3])) * w
                pose_i = _lerp_pose(cur_pose, pose_A, w)
                _push((xyz_i[0], xyz_i[1], xyz_i[2], pose_i[3], pose_i[4], pose_i[5]))
        # 贝塞尔 A → B（控制点 = P_k），姿态 A→B 线性
        arc = 0.5 * math.pi * radius
        nb = max(2, int(math.ceil(arc / step_mm)))
        for i in range(1, nb + 1):
            w = i / nb
            xyz_i = _quad_bezier(A, xyz[k], B, w)
            pose_i = _lerp_pose(pose_A, pose_B_start, w)
            _push((xyz_i[0], xyz_i[1], xyz_i[2], pose_i[3], pose_i[4], pose_i[5]))
        cur_pose = (B[0], B[1], B[2], pose_B_start[3], pose_B_start[4], pose_B_start[5])

    # 收尾：确保精确到达最后一个点
    if math.dist(cur_pose[:3], wps[-1].pose[:3]) > 1e-6 or not wps[-1].stop:
        _straight(cur_pose, wps[-1].pose, is_stop=True)
    return poses, s_list, stop_idx


# --------------------------------------------------------------------------- #
# 速度规划：前向-后向扫描 + 曲率限制
# --------------------------------------------------------------------------- #
@dataclass
class TrajectoryPlan:
    """规划结果：稠密位姿 + 时间轴。"""

    poses: list[Pose]
    s_mm: list[float]
    t_s: list[float]
    v_mm_s: list[float]
    stops: list[tuple[float, str]] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.t_s[-1] if self.t_s else 0.0

    def pose_at(self, t: float) -> Pose:
        """按时间取位姿（分段线性，时间间隔 2ms 级，足够 100Hz 下发）。"""
        if t <= 0:
            return self.poses[0]
        if t >= self.t_s[-1]:
            return self.poses[-1]
        lo, hi = 0, len(self.t_s) - 1
        while lo < hi - 1:
            mid = (lo + hi) // 2
            if self.t_s[mid] <= t:
                lo = mid
            else:
                hi = mid
        span = self.t_s[hi] - self.t_s[lo]
        w = 0.0 if span <= 1e-12 else (t - self.t_s[lo]) / span
        return _lerp_pose(self.poses[lo], self.poses[hi], w)


def plan_trajectory(waypoints: Sequence[Waypoint], *,
                    blend_mm: float = 25.0, step_mm: float = 2.0,
                    v_max_mm_s: float = 180.0, a_max_mm_s2: float = 420.0,
                    a_lat_mm_s2: float = 300.0,
                    w_max_deg_s: float = 35.0) -> TrajectoryPlan:
    """规划连续轨迹。

    参数含义：
    - ``blend_mm``：圆角半径，越大过弯越顺（但偏离原路径越多）
    - ``v_max_mm_s``：整体最高线速度
    - ``a_max_mm_s2``：切向加减速度上限
    - ``a_lat_mm_s2``：过弯时允许的横向加速度上限（决定过弯速度）
    """
    poses, s_mm, stop_idx = build_path(waypoints, blend_mm=blend_mm, step_mm=step_mm)
    n = len(poses)
    if n < 3:
        raise ValueError("路径点太少")
    s = np.asarray(s_mm, dtype=float)
    ds = np.diff(s)
    ds[ds < 1e-9] = 1e-9

    # 曲率：相邻两段方向夹角 / 平均弧长
    xyz = np.array([p[:3] for p in poses], dtype=float)
    d = np.diff(xyz, axis=0)
    seg_len = np.linalg.norm(d, axis=1)
    seg_len[seg_len < 1e-9] = 1e-9
    u = d / seg_len[:, None]
    kappa = np.zeros(n)
    for i in range(1, n - 1):
        cos_t = float(np.clip(np.dot(u[i - 1], u[i]), -1.0, 1.0))
        ang = math.acos(cos_t)
        arc = 0.5 * (seg_len[i - 1] + seg_len[i])
        kappa[i] = ang / max(arc, 1e-9)

    v = np.full(n, float(v_max_mm_s))
    # 姿态角速度限速：v ≤ ω_max / (dθ/ds)
    from robot.ik import rotation_angle_deg, rpy_to_matrix
    for i in range(1, n):
        dtheta = rotation_angle_deg(rpy_to_matrix(*poses[i - 1][3:]),
                                    rpy_to_matrix(*poses[i][3:]))
        dth_ds = dtheta / max(ds[i - 1], 1e-9)
        if dth_ds > 1e-9:
            v[i] = min(v[i], float(w_max_deg_s) / dth_ds)
    # 曲率限速
    for i in range(n):
        if kappa[i] > 1e-6:
            v[i] = min(v[i], math.sqrt(a_lat_mm_s2 / kappa[i]))
    # 停靠点 v=0
    for idx in stop_idx:
        if 0 <= idx < n:
            v[idx] = 0.0
    v[0] = 0.0
    v[-1] = 0.0
    # 前向扫描
    for i in range(1, n):
        v[i] = min(v[i], math.sqrt(max(v[i - 1] ** 2 + 2.0 * a_max_mm_s2 * ds[i - 1], 0.0)))
    # 后向扫描
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(max(v[i + 1] ** 2 + 2.0 * a_max_mm_s2 * ds[i], 0.0)))
    # 时间轴
    t = [0.0]
    for i in range(1, n):
        v_avg = 0.5 * (v[i - 1] + v[i])
        v_avg = max(v_avg, 0.5)   # 避免除零（停靠点附近用最低速度）
        t.append(t[-1] + ds[i - 1] / v_avg)
    stops = []
    for idx in stop_idx:
        if 0 <= idx < n:
            label = ""
            wps_stop = [w for w in waypoints if w.stop]
            if wps_stop:
                label = wps_stop[0].label if len(stops) == 0 else wps_stop[-1].label
            stops.append((round(float(t[idx]), 3), label))
    return TrajectoryPlan(
        poses=poses, s_mm=[float(x) for x in s], t_s=t, v_mm_s=[float(x) for x in v],
        stops=stops,
        meta={"blend_mm": blend_mm, "step_mm": step_mm, "v_max_mm_s": v_max_mm_s,
              "a_max_mm_s2": a_max_mm_s2, "a_lat_mm_s2": a_lat_mm_s2,
              "w_max_deg_s": w_max_deg_s,
              "n_points": n, "v_peak": round(float(np.max(v)), 1),
              "v_min_moving": round(float(np.min(v[v > 0.5])), 1) if np.any(v > 0.5) else 0.0},
    )


__all__ = ["Waypoint", "TrajectoryPlan", "build_path", "plan_trajectory"]
