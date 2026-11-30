#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PiPER X 运动学辅助（位姿误差 / 正解 / 数值 IK 校核），供安全运动层使用。

本模块**只读**复用 `drivers/_piper_x_kin.py`（厂商 piper_x URDF 正解），
不修改 `drivers/**`。末端位姿统一表示为 ``Pose = (x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg)``，
RPY 为 ZYX 内旋（``R = Rz(rz)·Ry(ry)·Rx(rx)``），与机械臂反馈一致。

说明：现场 PiPER X 的末端位姿由固件按 piper_x 运动学解算，与反馈一致到亚毫米
（见 configs/robot.yaml），因此本模块的正解可用于交叉校验；数值 IK 仅用于
「当前位姿是否被模型/固件一致地解释」这类离线校核，真实运动始终由固件内部 IK 完成。
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from drivers._piper_x_kin import (
    matrix_to_rpy,
    piper_x_fk,
    rotation_angle_deg,
    rpy_to_matrix,
)

# 末端位姿：(x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg)
Pose = tuple[float, float, float, float, float, float]


def pose_delta(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """两个位姿的误差：返回 (位置差 mm, 姿态测地角 deg)。"""
    if len(a) != 6 or len(b) != 6:
        raise ValueError("位姿需要 6 个分量 (x,y,z,rx,ry,rz)")
    pos = math.dist((a[0], a[1], a[2]), (b[0], b[1], b[2]))
    rot = rotation_angle_deg(rpy_to_matrix(*a[3:6]), rpy_to_matrix(*b[3:6]))
    return pos, rot


def fk(joints_deg: Sequence[float]) -> Pose:
    """PiPER X 正解：关节角(deg) → 末端位姿。"""
    x, y, z, rx, ry, rz = piper_x_fk(joints_deg)
    return (x, y, z, rx, ry, rz)


def fk_consistency(joints_deg: Sequence[float], pose: Sequence[float]) -> tuple[float, float]:
    """用 piper_x 正解交叉校验实测位姿，返回 (位置差 mm, 姿态差 deg)。"""
    return pose_delta(fk(joints_deg), pose)


def _rotvec_between(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """两个 RPY 位姿之间的旋转向量（rad, 轴*角），b 相对 a。"""
    ra = np.array(rpy_to_matrix(*a[3:6]), dtype=float)
    rb = np.array(rpy_to_matrix(*b[3:6]), dtype=float)
    rrel = rb @ ra.T
    ang = math.acos(max(-1.0, min(1.0, (np.trace(rrel) - 1.0) / 2.0)))
    axis = np.array([rrel[2, 1] - rrel[1, 2],
                     rrel[0, 2] - rrel[2, 0],
                     rrel[1, 0] - rrel[0, 1]], dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.zeros(3)
    return ang * axis / norm


def numeric_ik(pose: Sequence[float], seed_deg: Sequence[float], *,
               max_iter: int = 200, tol_mm: float = 0.05,
               tol_deg: float = 0.05, damping: float = 0.05) -> dict:
    """阻尼最小二乘数值 IK（仅离线校核，不下发）。

    返回 dict：``joints_deg`` 解、``pos_err_mm``/``rot_err_deg`` 残差、
    ``iterations`` 迭代次数、``converged`` 是否收敛。
    """
    if len(seed_deg) != 6:
        raise ValueError("seed 需要 6 个关节角")
    q = [float(v) for v in seed_deg]
    target = np.array(pose, dtype=float)
    eps = 1e-4  # 度
    it = 0
    pos_err = rot_err = float("inf")
    for it in range(1, max_iter + 1):
        cur = np.array(fk(q), dtype=float)
        dp = target[:3] - cur[:3]
        dr = _rotvec_between(cur, target)
        pos_err = float(np.linalg.norm(dp))
        rot_err = math.degrees(float(np.linalg.norm(dr)))
        if pos_err <= tol_mm and rot_err <= tol_deg:
            break
        jac = np.zeros((6, 6))
        for k in range(6):
            qq = list(q)
            qq[k] += eps
            nxt = np.array(fk(qq), dtype=float)
            jac[:3, k] = (nxt[:3] - cur[:3]) / eps
            jac[3:, k] = _rotvec_between(cur, nxt) / math.radians(eps)
        err = np.concatenate([dp, dr])
        jjt = jac @ jac.T + (damping ** 2) * np.eye(6)
        dq = jac.T @ np.linalg.solve(jjt, err)  # 度
        # 单步限幅，避免数值发散
        step = float(np.max(np.abs(dq)))
        if step > 5.0:
            dq *= 5.0 / step
        q = [v + float(d) for v, d in zip(q, dq)]
    return {
        "joints_deg": tuple(q),
        "pos_err_mm": pos_err,
        "rot_err_deg": rot_err,
        "iterations": it,
        "converged": bool(pos_err <= tol_mm and rot_err <= tol_deg),
    }


def wrap_deg(v: float) -> float:
    """把角度归一到 (-180, 180]。"""
    return math.degrees(math.atan2(math.sin(math.radians(v)), math.cos(math.radians(v))))


__all__ = [
    "Pose",
    "pose_delta",
    "fk",
    "fk_consistency",
    "numeric_ik",
    "wrap_deg",
    "rpy_to_matrix",
    "matrix_to_rpy",
    "rotation_angle_deg",
]
