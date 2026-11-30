#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PiPER X 正运动学 + 位姿误差工具（供 drivers/piper_robot.py --check 使用）。

为什么不用 ``piper_sdk.kinematics.piper_fk``：
    现场两只臂实测为 **PiPER X**（零位末端姿态 RPY = (-85°, 0°, -90°)），
    而 piper_sdk 0.7.0a1 的 ``piper_fk`` 实现的是 **PiPER H** 的 DH 模型
    （零位 RPY = (0°, 85°, 0°)）。用 piper_h 模型由关节角反算末端位姿，
    与反馈位姿相差 RMS 43.7 mm / 旋转 127°——这是**模型选错**，不是反馈错误。
    改用厂商 piper_x URDF 正运动学后，与反馈位姿一致到亚毫米（实测 ≈0.2 mm / 0.01°）。

URDF 来源：agilexrobotics/agx_arm_urdf → ``piper_x/urdf/piper_x_description.urdf``
    6 个关节均为绕自身 z 轴的转动，origin 的 xyz(m)/rpy(rad) 固定变换已内联。
    URDF 在 base_link→TCP 之间给出，零位末端位姿 [96.64, 0, 216.81] mm 与 SDK demo
    注释的 piper_x 零位 [96.897, 0, 216.827] mm 一致（差 0.26 mm，为固件与 URDF 参数舍入）。

本文件为下划线开头的辅助模块，不属于 CONTRACT 规定的对外接口。
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Sequence

# 6 个关节的固定变换：(origin_xyz_m, origin_rpy_rad)，此后绕自身 z 轴转 q_i
_PIPER_X_JOINTS: tuple[tuple[Sequence[float], Sequence[float]], ...] = (
    ((0.0, 0.0, 0.123), (0.0, 0.0, math.pi)),
    ((0.0, 0.0, 0.0), (-math.pi / 2, -3.005806, -math.pi)),
    ((0.28503, 0.0, 0.0), (0.0, 0.0, 2.8380798)),
    ((0.27364, 0.0, 0.0), (0.0, 0.0, 0.0806342)),
    ((0.07466, 0.0, 0.0), (-math.pi / 2, math.pi / 2, 0.0)),
    ((0.0, -0.035, 0.0), (math.pi / 2, 0.0, 0.0)),
)

_Matrix = list[list[float]]


def rpy_to_matrix(r_deg: float, p_deg: float, y_deg: float) -> _Matrix:
    """RPY(ZYX 内旋, R = Rz·Ry·Rx) → 3x3 旋转矩阵。"""
    r, p, y = math.radians(r_deg), math.radians(p_deg), math.radians(y_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def matrix_to_rpy(R: _Matrix) -> tuple[float, float, float]:
    """3x3 旋转矩阵 → RPY(ZYX) 度。"""
    pitch = math.degrees(math.atan2(-R[2][0], math.hypot(R[0][0], R[1][0])))
    yaw = math.degrees(math.atan2(R[1][0], R[0][0]))
    roll = math.degrees(math.atan2(R[2][1], R[2][2]))
    return roll, pitch, yaw


def rotation_angle_deg(ra: _Matrix, rb: _Matrix) -> float:
    """两个旋转矩阵之间的测地角（度）。"""
    trace = sum(ra[k][0] * rb[k][0] + ra[k][1] * rb[k][1] + ra[k][2] * rb[k][2]
                for k in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))


def _mat_mul(a: _Matrix, b: _Matrix) -> _Matrix:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _mat_vec(a: _Matrix, v: Sequence[float]) -> tuple[float, float, float]:
    return (a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
            a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
            a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2])


def _rot_z(theta_rad: float) -> _Matrix:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def piper_x_fk(joints_deg: Sequence[float]) -> tuple[float, float, float, float, float, float]:
    """PiPER X 正运动学：关节角(度) → 末端位姿 (x,y,z mm, rx,ry,rz deg, ZYX 欧拉)。

    逐节点累乘 T = T · Trans(xyz) · R_fixed · Rz(q)；t 用**累乘前**的 R 变换 origin。
    """
    if len(joints_deg) != 6:
        raise ValueError("需要 6 个关节角")
    R: _Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    t = [0.0, 0.0, 0.0]
    for (xyz, rpy), q_deg in zip(_PIPER_X_JOINTS, joints_deg):
        R_fixed = rpy_to_matrix(*[math.degrees(a) for a in rpy])
        R_next = _mat_mul(R, _mat_mul(R_fixed, _rot_z(math.radians(q_deg))))
        t_next = [t[i] + _mat_vec(R, xyz)[i] for i in range(3)]
        R, t = R_next, t_next
    rx, ry, rz = matrix_to_rpy(R)
    return (t[0] * 1000.0, t[1] * 1000.0, t[2] * 1000.0, rx, ry, rz)


def pose_errors(states: Iterable[Any],
                fk_func: Callable[[Sequence[float]], Sequence[float]]) -> dict[str, float]:
    """逐样本比较 fk_func(关节角) 与 RobotState 的位姿反馈，返回误差统计。"""
    dx: list[float] = []
    dy: list[float] = []
    dz: list[float] = []
    rot: list[float] = []
    for st in states:
        x, y, z, rx, ry, rz = fk_func(st.joints_deg)
        dx.append(x - st.x_mm)
        dy.append(y - st.y_mm)
        dz.append(z - st.z_mm)
        rot.append(rotation_angle_deg(rpy_to_matrix(rx, ry, rz),
                                      rpy_to_matrix(st.rx_deg, st.ry_deg, st.rz_deg)))
    n = max(1, len(dx))
    return {
        "mean_dx_mm": sum(dx) / n,
        "mean_dy_mm": sum(dy) / n,
        "mean_dz_mm": sum(dz) / n,
        "rms_mm": math.sqrt(sum(v * v for v in dx + dy + dz) / (3 * n)),
        "mean_rot_deg": sum(rot) / n,
        "max_rot_deg": max(rot) if rot else 0.0,
        "n": float(n),
    }
