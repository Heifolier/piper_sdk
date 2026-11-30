#!/usr/bin/env python3
"""动作块解码：把 π0.5 输出的 action chunk 转成可安全执行的「步」。

两种约定：
- ``droid``（对齐 pi05_droid）：8 维 = [dx,dy,dz, drx,dry,drz, gripper, pad]
  其中平移/旋转按 ``delta_trans_scale_mm`` / ``delta_rot_scale_deg`` 缩放为增量；
  gripper 按阈值二值化到「张开 / 闭合」。
- ``piper``（为 PiPER 微调定义）：7 维 = [dq1..dq6, gripper]，
  关节增量按 ``delta_joint_scale_deg`` 缩放，gripper 用归一化阈值。

所有增量都会被 ``safety.max_delta_*`` 再截断一次（执行层 `robot/control.py` 还有硬限制）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class ActionStep:
    """单步动作（相对当前状态）。"""

    kind: str                     # "pose" | "joint"
    delta: tuple[float, ...]      # pose: (dx,dy,dz,drx,dry,drz) mm/deg；joint: 6 个 deg
    gripper_mm: float | None      # None=不动夹爪
    raw: tuple[float, ...]        # 原始动作（留档/调试）
    clipped: bool = False


def _clip(v: float, lim: float) -> tuple[float, bool]:
    c = float(np.clip(v, -lim, lim))
    return c, (abs(c - v) > 1e-9)


def _gripper_from_value(value: float, cfg: dict[str, Any]) -> float | None:
    """归一化夹爪动作 -> 目标开口 mm。"""
    a = cfg.get("action", {})
    thr = float(a.get("gripper_threshold", 0.5))
    invert = bool(a.get("gripper_invert", False))
    open_mm = float(a.get("gripper_max_mm", 69.3))
    want_open = (value > thr) != invert
    return open_mm if want_open else 0.0


def decode_chunk(
    schema: str, actions: np.ndarray, cfg: dict[str, Any]
) -> list[ActionStep]:
    """把 (T, D) 动作块解码成 ActionStep 列表。"""
    acts = np.asarray(actions, dtype=np.float64)
    if acts.ndim == 1:
        acts = acts[None, :]
    a = cfg.get("action", {})
    s = cfg.get("safety", {})
    t_scale = float(a.get("delta_trans_scale_mm", 10.0))
    r_scale = float(a.get("delta_rot_scale_deg", 10.0))
    j_scale = float(a.get("delta_joint_scale_deg", 5.0))
    clamp = float(a.get("clamp_action", 1.0))
    max_mm = float(s.get("max_delta_mm", 20.0))
    max_deg = float(s.get("max_delta_deg", 5.0))

    steps: list[ActionStep] = []
    for row in acts:
        raw = tuple(float(v) for v in row)
        clipped = False
        # 第一层：原始动作量级健全性截断（防止 NaN/离谱值；正常策略输出在 [-1,1]）
        vals = [float(np.clip(v, -clamp, clamp)) for v in raw]
        if any(abs(x - y) > 1e-9 for x, y in zip(vals, raw)):
            clipped = True
        # 第二层：换算成物理增量后再按 max_delta_* 截断（见下方 _clip）
        if schema == "droid":
            if len(vals) < 7:
                raise ValueError(f"droid 动作至少 7 维，实际 {len(vals)}")
            dx, ok1 = _clip(vals[0] * t_scale, max_mm)
            dy, ok2 = _clip(vals[1] * t_scale, max_mm)
            dz, ok3 = _clip(vals[2] * t_scale, max_mm)
            drx, ok4 = _clip(vals[3] * r_scale, max_deg)
            dry, ok5 = _clip(vals[4] * r_scale, max_deg)
            drz, ok6 = _clip(vals[5] * r_scale, max_deg)
            clipped = clipped or any((ok1, ok2, ok3, ok4, ok5, ok6))
            grip = _gripper_from_value(vals[6], cfg)
            steps.append(ActionStep("pose", (dx, dy, dz, drx, dry, drz), grip, raw, clipped))
        elif schema == "piper":
            if len(vals) < 7:
                raise ValueError(f"piper 动作至少 7 维，实际 {len(vals)}")
            dq = []
            for k in range(6):
                v, ok = _clip(vals[k] * j_scale, max_deg)
                dq.append(v)
                clipped = clipped or ok
            grip = _gripper_from_value(vals[6], cfg)
            steps.append(ActionStep("joint", tuple(dq), grip, raw, clipped))
        else:
            raise ValueError(f"未知 schema: {schema!r}")
    return steps


def apply_pose_delta(
    pose: Sequence[float], delta: Sequence[float]
) -> tuple[float, float, float, float, float, float]:
    """(x,y,z,rx,ry,rz) + 增量 -> 新位姿（角度直接相加，欧拉 ZYX 小角度近似）。"""
    p = list(map(float, pose))
    d = list(map(float, delta))
    return (p[0] + d[0], p[1] + d[1], p[2] + d[2],
            p[3] + d[3], p[4] + d[4], p[5] + d[5])


def apply_joint_delta(
    joints_deg: Sequence[float], delta: Sequence[float]
) -> list[float]:
    return [float(j) + float(d) for j, d in zip(joints_deg, delta)]
