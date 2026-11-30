#!/usr/bin/env python3
"""π0.5 观测构造：把 PiPER + 腕部相机的实时状态转成 openpi policy 的观测字典。

支持两种 schema：
- ``droid``：对齐官方 pi05_droid checkpoint（DROID 约定），用于**当下验证管线通**；
- ``piper``：为 PiPER 微调定义的原生格式（7 维 state = 6 关节 + 夹爪）。

只读：只调用 ``PiperRobot.state()`` 与 ``DepthCamera.read()``，不下发任何运动指令。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class ObsBundle:
    """一次观测：策略输入字典 + 原始参考量（供动作解码与日志用）。"""

    obs: dict[str, np.ndarray]
    tick_ns: int
    joints_deg: tuple[float, ...]
    gripper_mm: float
    pose_mm_deg: tuple[float, float, float, float, float, float]
    bgr: np.ndarray


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def build_droid_obs(
    bgr: np.ndarray,
    robot_state: Any,
    *,
    prompt: str,
    image_size: int = 224,
    wrist_key: str = "observation/wrist_image_left",
    state_key: str = "observation/joint_position",
    gripper_key: str = "observation/gripper_position",
) -> ObsBundle:
    """构造 DROID 格式观测（pi05_droid 直接可推理）。

    DROID 约定：外置相机 1 路 + 腕部相机 1 路 + 7 关节角 + 1 夹爪位置。
    本平台只有腕部相机，因此把腕部图同时喂给 ``exterior`` 与 ``wrist`` 两路
    （只为验证管线；真实微调时应使用 PiPER 原生 schema）。
    """
    img = _resize(bgr, image_size)
    joints = np.asarray(robot_state.joints_deg, dtype=np.float32)
    if joints.size != 6:
        raise ValueError(f"关节数应为 6，实际 {joints.size}")
    gripper = float(robot_state.gripper_mm or 0.0) / 1000.0  # DROID 用米制夹爪位置量级
    obs = {
        "observation/exterior_image_1_left": img,
        wrist_key: img,
        state_key: np.concatenate([joints, np.zeros(1, dtype=np.float32)])[:7],
        gripper_key: np.array([gripper], dtype=np.float32),
        "prompt": prompt,
    }
    return ObsBundle(
        obs=obs, tick_ns=time.monotonic_ns(),
        joints_deg=tuple(float(v) for v in joints), gripper_mm=float(robot_state.gripper_mm or 0.0),
        pose_mm_deg=(robot_state.x_mm, robot_state.y_mm, robot_state.z_mm,
                     robot_state.rx_deg, robot_state.ry_deg, robot_state.rz_deg),
        bgr=bgr,
    )


def build_piper_obs(
    bgr: np.ndarray,
    robot_state: Any,
    *,
    prompt: str,
    image_size: int = 224,
    image_key: str = "observation/wrist_image",
    state_key: str = "observation/state",
    joint_unit: str = "rad",
) -> ObsBundle:
    """构造 PiPER 原生观测（供自定义 ``pi05_piper`` config 使用）。

    state = 6 关节（rad 或 deg）+ 1 夹爪（归一化到 [0,1]，基于实测最大开度 69.3mm）。
    """
    img = _resize(bgr, image_size)
    joints_deg = np.asarray(robot_state.joints_deg, dtype=np.float32)
    if joints_deg.size != 6:
        raise ValueError(f"关节数应为 6，实际 {joints_deg.size}")
    if joint_unit == "rad":
        joints = np.deg2rad(joints_deg)
    elif joint_unit == "deg":
        joints = joints_deg
    else:
        raise ValueError(f"joint_unit 只能是 rad/deg，收到 {joint_unit!r}")
    grip_norm = float(np.clip((robot_state.gripper_mm or 0.0) / 69.3, 0.0, 1.0))
    obs = {
        image_key: img,
        state_key: np.concatenate([joints, np.array([grip_norm], dtype=np.float32)]),
        "prompt": prompt,
    }
    return ObsBundle(
        obs=obs, tick_ns=time.monotonic_ns(),
        joints_deg=tuple(float(v) for v in joints_deg),
        gripper_mm=float(robot_state.gripper_mm or 0.0),
        pose_mm_deg=(robot_state.x_mm, robot_state.y_mm, robot_state.z_mm,
                     robot_state.rx_deg, robot_state.ry_deg, robot_state.rz_deg),
        bgr=bgr,
    )


def build_obs(
    schema: str, bgr: np.ndarray, robot_state: Any, prompt: str, **kwargs: Any
) -> ObsBundle:
    """按 schema 分派。"""
    s = schema.lower()
    if s == "droid":
        return build_droid_obs(bgr, robot_state, prompt=prompt, **kwargs)
    if s == "piper":
        return build_piper_obs(bgr, robot_state, prompt=prompt, **kwargs)
    raise ValueError(f"未知 schema: {schema!r}（可选 droid/piper）")
