"""几何工具：RPY/旋转矩阵互转、位姿距离（采集端与筛选端共用）。

约定：机械臂 SDK 返回的 RPY（rx, ry, rz，单位度）按 **ZYX 内旋** 解释，
即 R = Rz(rz) · Ry(ry) · Rx(rx)。该约定仅用于采集端的多样性/静止判定，
标定求解端如需不同约定可自行转换 RPY（原始值已完整保存在 CSV/JSON 中）。
"""
from __future__ import annotations

import math

import numpy as np


def rpy_deg_to_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """RPY(度) -> 3x3 旋转矩阵，R = Rz·Ry·Rx。"""
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """两个旋转矩阵之间的夹角（度），范围 [0, 180]。"""
    cos_v = (float(np.trace(rot_a.T @ rot_b)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_v))))


def rotation_vector_from_rpy(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """RPY -> 旋转向量（Rodrigues），用于旋转轴多样性打分。"""
    rot = rpy_deg_to_matrix(rx_deg, ry_deg, rz_deg)
    # 直接解析 Rodrigues，避免依赖 cv2
    cos_v = max(-1.0, min(1.0, (float(np.trace(rot)) - 1.0) / 2.0))
    angle = math.acos(cos_v)
    if angle < 1e-9:
        return np.zeros(3, dtype=np.float64)
    if abs(math.pi - angle) < 1e-6:
        # 接近 180°：从 R+I 取列向量
        mat = (rot + np.eye(3)) / 2.0
        axis = np.sqrt(np.maximum(np.diag(mat), 0.0))
        return axis * angle
    axis = np.array(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]],
        dtype=np.float64,
    ) / (2.0 * math.sin(angle))
    return axis * angle


def axis_angle_between(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """两个旋转轴方向的夹角（度）；退化情形返回 0。"""
    norm_a = float(np.linalg.norm(rot_a))
    norm_b = float(np.linalg.norm(rot_b))
    if norm_a < 1e-9 or norm_b < 1e-9:
        return 0.0
    cos_v = float(np.dot(rot_a, rot_b) / (norm_a * norm_b))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_v))))


def pose_translation_distance_mm(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """两个末端位置（mm）的欧氏距离。"""
    return math.dist(a, b)
