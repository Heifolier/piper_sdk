"""旋转 / 齐次变换工具。

坐标约定（全工程统一）：
- ``A_T_B`` 表示把 B 系坐标映射到 A 系的 4x4 齐次变换矩阵：``p_A = A_T_B @ p_B``。
- 平移在内部统一用**米**；输入若为毫米由 session 层负责转换。
- RPY 约定默认 ``zyx``：``R = Rz(rz) @ Ry(ry) @ Rx(rx)``（roll-pitch-yaw），
  与 PiPER SDK 的 RX/RY/RZ 语义一致（见 configs/calibration.yaml 的 rpy_convention）。
- 旋转向量 <-> 旋转矩阵一律用 ``cv2.Rodrigues``。
"""
from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

try:  # scipy 已安装时优先；缺失时退回手写四元数平均
    from scipy.spatial.transform import Rotation as _SciRotation
except Exception:  # pragma: no cover - 仅供无 scipy 环境兜底
    _SciRotation = None


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rpy_to_matrix(rx: float, ry: float, rz: float, convention: str = "zyx") -> np.ndarray:
    """RPY(弧度) -> 旋转矩阵。

    convention='zyx'（默认，roll-pitch-yaw）：R = Rz(rz) @ Ry(ry) @ Rx(rx)
    convention='xyz'：R = Rx(rx) @ Ry(ry) @ Rz(rz)
    """
    conv = str(convention).lower()
    if conv == "zyx":
        return _rot_z(rz) @ _rot_y(ry) @ _rot_x(rx)
    if conv == "xyz":
        return _rot_x(rx) @ _rot_y(ry) @ _rot_z(rz)
    raise ValueError(f"不支持的 RPY 约定: {convention!r}（可选 zyx / xyz）")


def matrix_to_rpy(R: np.ndarray, convention: str = "zyx") -> tuple[float, float, float]:
    """旋转矩阵 -> RPY(弧度)，与 :func:`rpy_to_matrix` 互逆（处理万向锁）。"""
    R = np.asarray(R, dtype=np.float64)
    conv = str(convention).lower()
    if conv == "zyx":
        sy = float(np.clip(-R[2, 0], -1.0, 1.0))
        ry = math.asin(sy)
        if abs(sy) < 1.0 - 1e-9:
            rx = math.atan2(R[2, 1], R[2, 2])
            rz = math.atan2(R[1, 0], R[0, 0])
        else:  # 万向锁：固定 rz = 0
            rx = math.atan2(-R[1, 2], R[1, 1])
            rz = 0.0
        return rx, ry, rz
    if conv == "xyz":
        sy = float(np.clip(R[0, 2], -1.0, 1.0))
        ry = math.asin(sy)
        if abs(sy) < 1.0 - 1e-9:
            rx = math.atan2(-R[1, 2], R[2, 2])
            rz = math.atan2(-R[0, 1], R[0, 0])
        else:
            rx = math.atan2(R[2, 1], R[1, 1])
            rz = 0.0
        return rx, ry, rz
    raise ValueError(f"不支持的 RPY 约定: {convention!r}（可选 zyx / xyz）")


def make_transform(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    """(R, t) -> 4x4 齐次矩阵（t 单位米）。"""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def split_transform(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4x4 齐次矩阵 -> (R, t)。"""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"期望 4x4 齐次矩阵，实际 shape={T.shape}")
    return T[:3, :3].copy(), T[:3, 3].copy()


def invert_transform(T: np.ndarray) -> np.ndarray:
    """4x4 齐次矩阵求逆（利用旋转正交性，避免通用求逆误差）。"""
    R, t = split_transform(T)
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def apply_transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """把 (N,3) 点集从 B 系变换到 A 系。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts @ T[:3, :3].T + T[:3, 3]


def rotation_vector(R: np.ndarray, degrees: bool = False) -> np.ndarray:
    """旋转矩阵 -> 旋转向量（cv2.Rodrigues），可选角度制。"""
    rvec = cv2.Rodrigues(np.asarray(R, dtype=np.float64))[0].reshape(3)
    return np.degrees(rvec) if degrees else rvec


def rot_angle_rad(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """两个旋转之间的夹角（弧度）。"""
    return float(np.linalg.norm(cv2.Rodrigues(Ra @ np.asarray(Rb).T)[0]))


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return math.degrees(rot_angle_rad(Ra, Rb))


def quaternion_xyzw(R: np.ndarray) -> list[float]:
    """旋转矩阵 -> 四元数 [x, y, z, w]（单位四元数，w>=0 归一化）。"""
    R = np.asarray(R, dtype=np.float64)
    if _SciRotation is not None:
        q = _SciRotation.from_matrix(R).as_quat()  # xyzw
        return [float(v) for v in q]
    tr = float(np.trace(R))  # 兜底：标准 Shepperd 方法
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    if q[3] < 0:
        q = -q
    return [float(v) for v in q]


def _rot_from_quat_xyzw(q: Sequence[float]) -> np.ndarray:
    """四元数 [x, y, z, w] -> 旋转矩阵。"""
    x, y, z, w = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(4)]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        raise ValueError("零四元数无法转旋转矩阵")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mean_rotation(Rs: Sequence[np.ndarray]) -> np.ndarray:
    """旋转矩阵的平均（四元数平均 / Markley 特征向量法），返回正交矩阵。"""
    mats = np.asarray(Rs, dtype=np.float64)
    if mats.shape[0] == 1:
        return mats[0].copy()
    if _SciRotation is not None:
        return _SciRotation.from_matrix(mats).mean().as_matrix()
    quats = np.array([quaternion_xyzw(R) for R in mats], dtype=np.float64)
    if np.sum(quats[:, 3]) < 0:  # 统一半球
        quats = -quats
    M = quats.T @ quats
    w, v = np.linalg.eigh(M)
    q = v[:, int(np.argmax(w))]
    q /= np.linalg.norm(q)
    x, y, z, w4 = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w4), 2 * (x * z + y * w4)],
            [2 * (x * y + z * w4), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w4)],
            [2 * (x * z - y * w4), 2 * (y * z + x * w4), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose_metrics(Ts: Sequence[np.ndarray]) -> dict[str, float]:
    """一组同构位姿的离散度指标（单位：mm / deg）。

    定义（报告里会再次注明）：
    - ``trans_std_mm``：各样本平移与均值平移距离的 RMS（mm）
    - ``trans_range_mm``：各样本平移两两距离的最大值（mm）
    - ``rot_std_deg``：各样本旋转与均值旋转夹角的 RMS（deg）
    - ``rot_range_deg``：各样本旋转两两夹角的最大值（deg）
    """
    n = len(Ts)
    if n == 0:
        return {k: 0.0 for k in ("trans_std_mm", "trans_range_mm", "rot_std_deg", "rot_range_deg")}
    ts = np.array([np.asarray(T, dtype=np.float64)[:3, 3] for T in Ts], dtype=np.float64)
    Rs = [np.asarray(T, dtype=np.float64)[:3, :3] for T in Ts]
    t_mean = ts.mean(axis=0)
    R_mean = mean_rotation(Rs)
    dev_t = np.linalg.norm(ts - t_mean, axis=1) * 1000.0
    dev_r = np.array([rot_angle_deg(R, R_mean) for R in Rs], dtype=np.float64)
    if n >= 2:
        pair_t = np.linalg.norm(ts[:, None, :] - ts[None, :, :], axis=2) * 1000.0
        pair_r = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                pair_r[i, j] = pair_r[j, i] = rot_angle_deg(Rs[i], Rs[j])
        trans_range = float(pair_t.max())
        rot_range = float(pair_r.max())
    else:
        trans_range = 0.0
        rot_range = 0.0
    return {
        "trans_std_mm": float(np.sqrt(np.mean(dev_t**2))),
        "trans_range_mm": trans_range,
        "rot_std_deg": float(np.sqrt(np.mean(dev_r**2))),
        "rot_range_deg": rot_range,
    }


def per_sample_errors(Ts: Sequence[np.ndarray]) -> list[tuple[float, float]]:
    """每个样本相对均值位姿的 (平移偏差 mm, 旋转夹角 deg)。"""
    if len(Ts) == 0:
        return []
    ts = np.array([np.asarray(T, dtype=np.float64)[:3, 3] for T in Ts], dtype=np.float64)
    Rs = [np.asarray(T, dtype=np.float64)[:3, :3] for T in Ts]
    t_mean = ts.mean(axis=0)
    R_mean = mean_rotation(Rs)
    out: list[tuple[float, float]] = []
    for i, T in enumerate(Ts):
        out.append(
            (
                float(np.linalg.norm(ts[i] - t_mean) * 1000.0),
                float(rot_angle_deg(Rs[i], R_mean)),
            )
        )
    return out
