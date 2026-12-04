#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DROID(pi05_droid) 观测/动作适配层 —— 按 openpi 官方规范把 PiPER 的
相机图像与关节状态转成 DROID 策略期望的格式，并把策略输出解码回 PiPER 可执行量。

规范来源（openpi 源码/checkpoint）：
  - openpi/src/openpi/policies/droid_policy.py: DroidInputs / DroidOutputs
  - checkpoints/pi05_droid_pytorch/assets/droid/norm_stats.json
  输入（每项必须齐全）：
    observation/exterior_image_1_left : HWC uint8，外部（第三视角）相机
    observation/wrist_image_left      : HWC uint8，腕部相机
    observation/joint_position        : (7,) float，**弧度**（DROID 为 7 轴 Franka）
    observation/gripper_position      : (1,) float，**0~1 归一化**，0=张开 1=闭合
    prompt                            : str
  输出 8 维（服务端已反归一化，单位即真实单位）：
    [0:3] ΔEEF 平移 单位 **米**
    [3:6] ΔEEF 旋转 单位 **弧度**
    [6]   夹爪 0=张开 1=闭合
    [7]   其他（忽略）
"""
from __future__ import annotations

import numpy as np

IMAGE_SIZE = 224
GRIPPER_MAX_MM = 69.3      # PiPER 夹爪最大开度（mm）
DEFAULT_MAX_MM = 12.0      # 单步平移限幅
DEFAULT_MAX_DEG = 3.0      # 单步旋转限幅


def build_droid_obs(wrist_bgr: np.ndarray, ext_bgr: np.ndarray, state, prompt: str) -> dict:
    """按 DROID 规范构造观测。state 需有 joints_deg(6) 与 gripper_mm。"""
    import cv2

    def prep(img):
        if img is None:
            img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
        return cv2.resize(np.asarray(img), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)

    joints_rad = np.deg2rad(np.asarray(state.joints_deg, dtype=np.float32).reshape(-1))
    if joints_rad.size != 6:
        raise ValueError(f"PiPER 应有 6 个关节，实际 {joints_rad.size}")
    joint_position = np.concatenate([joints_rad, np.zeros(1, dtype=np.float32)])[:7]

    # PiPER: 0mm=闭合, 69.3mm=张开；DROID: 0=张开, 1=闭合
    g_mm = float(state.gripper_mm if state.gripper_mm is not None else 0.0)
    grip_norm = float(np.clip(1.0 - g_mm / GRIPPER_MAX_MM, 0.0, 1.0))

    return {
        "observation/exterior_image_1_left": prep(ext_bgr),
        "observation/wrist_image_left": prep(wrist_bgr),
        "observation/joint_position": joint_position.astype(np.float32),
        "observation/gripper_position": np.array([grip_norm], dtype=np.float32),
        "prompt": prompt,
    }


def decode_droid_actions(chunk: np.ndarray, *, max_mm: float = DEFAULT_MAX_MM,
                         max_deg: float = DEFAULT_MAX_DEG,
                         gripper_max_mm: float = GRIPPER_MAX_MM,
                         pace_scale: float = 1.0) -> list[dict]:
    """把服务端返回的 8 维动作块（真实单位）解码成步骤增量。

    pace_scale：控制频率补偿。策略按 ~15Hz 训练；若我们执行更慢，
    用 pace_scale=15*实际执行周期(秒) 放大每步增量（默认 1.0 不放大）。
    """
    out = []
    for row in np.atleast_2d(chunk):
        row = np.asarray(row, dtype=np.float64).reshape(-1)
        if row.size < 7:
            raise ValueError(f"动作维度不足: {row.size}")
        dx = float(np.clip(row[0] * 1000.0 * pace_scale, -max_mm, max_mm))   # m -> mm
        dy = float(np.clip(row[1] * 1000.0 * pace_scale, -max_mm, max_mm))
        dz = float(np.clip(row[2] * 1000.0 * pace_scale, -max_mm, max_mm))
        drx = float(np.clip(np.rad2deg(row[3]) * pace_scale, -max_deg, max_deg))  # rad -> deg
        dry = float(np.clip(np.rad2deg(row[4]) * pace_scale, -max_deg, max_deg))
        drz = float(np.clip(np.rad2deg(row[5]) * pace_scale, -max_deg, max_deg))
        # 夹爪：0=张开, 1=闭合
        close = float(row[6]) > 0.5
        out.append({
            "dx": dx, "dy": dy, "dz": dz,
            "drx": drx, "dry": dry, "drz": drz,
            "gripper_mm": 0.0 if close else gripper_max_mm,
            "raw": row[:8].tolist(),
        })
    return out


def self_check() -> list[str]:
    """对照 openpi 的 make_droid_example 校验键名/形状/单位。"""
    import sys
    sys.path.insert(0, "/home/wjh/openpi/src")
    from openpi.policies.droid_policy import make_droid_example

    msgs: list[str] = []
    ex = make_droid_example()
    # 构造一个假的 state
    class _S:
        joints_deg = [10.0, 90.0, -100.0, 70.0, 0.0, 0.0]
        gripper_mm = 35.0
    obs = build_droid_obs(np.zeros((480, 640, 3), np.uint8),
                          np.zeros((480, 640, 3), np.uint8), _S, "do something")

    missing = [k for k in ex if k not in obs]
    extra = [k for k in obs if k not in ex]
    msgs.append(f"键名: 缺 {missing or '无'} / 多 {extra or '无'}")
    for k in ex:
        if k == "prompt":
            continue
        a, b = np.asarray(obs[k]), np.asarray(ex[k])
        msgs.append(f"  {k}: 我们 {a.shape}{a.dtype} vs 官方 {b.shape}{b.dtype} "
                    + ("OK" if a.shape == b.shape else "!! 形状不符"))
    # 单位抽查
    msgs.append(f"  joint_position 前两维(弧度): {np.asarray(obs['observation/joint_position'])[:2]}"
                f"  (10°,90° -> {np.deg2rad(10):.3f},{np.deg2rad(90):.3f})")
    msgs.append(f"  gripper_position: {np.asarray(obs['observation/gripper_position'])} "
                f"(35mm->{1-35/69.3:.3f})")
    # 解码抽查：米/弧度 -> 毫米/度
    fake = np.array([[0.01, -0.02, 0.03, 0.1, -0.2, 0.05, 0.8, 0.0]])
    acts = decode_droid_actions(fake)
    msgs.append(f"  解码: dx={acts[0]['dx']:.1f}mm dy={acts[0]['dy']:.1f}mm dz={acts[0]['dz']:.1f}mm "
                f"drx={acts[0]['drx']:.1f}° dry={acts[0]['dry']:.1f}° 夹爪={acts[0]['gripper_mm']:.1f}mm")
    return msgs


if __name__ == "__main__":
    print("\n".join(self_check()))
