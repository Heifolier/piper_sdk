"""视觉几何工具：像素 ↔ 相机系 ↔ 基座系 的坐标变换。

坐标约定（全工程统一，与 calibration/transforms.py 一致）：
- ``A_T_B`` 表示 4x4 齐次变换，把 B 系坐标映射到 A 系：``p_A = A_T_B @ p_B``；
- 平移**全部用米**；机械臂 ``RobotState`` 的 mm / deg 在进函数时换算；
- 机械臂 SDK 的末端姿态 RPY 为 **ZYX 内旋**：``R = Rz(rz) @ Ry(ry) @ Rx(rx)``；
- 像素反投影使用**彩色（已对齐深度）**内参；有畸变系数时先做 undistortPoints 再反投影，
  这样 ``depth_mm``（沿光轴 z）与 ``(u,v)`` 的几何关系才是准确的。

典型链路::

    B_T_E = robot_state_to_base(arm.state())          # 末端 -> 基座
    T_EC  = load_handeye("results/handeye.yaml")      # 相机 -> 末端
    P_B   = pixel_to_base(u, v, depth_mm, K, B_T_E, T_EC, dist=dist)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

__all__ = [
    "rpy_deg_to_matrix",
    "matrix_to_rpy_deg",
    "make_transform",
    "invert_transform",
    "apply_transform",
    "deproject",
    "project",
    "robot_state_to_base",
    "to_base",
    "pixel_to_base",
    "load_handeye",
    "board_center",
]


def rpy_deg_to_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """RPY(度, ZYX 内旋) -> 3x3 旋转矩阵：``R = Rz @ Ry @ Rx``。"""
    r, p, y = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
         [-sp, cp * sr, cp * cr]],
        dtype=np.float64,
    )


def matrix_to_rpy_deg(R: np.ndarray) -> tuple[float, float, float]:
    """3x3 旋转矩阵 -> RPY(度, ZYX)，与 :func:`rpy_deg_to_matrix` 互逆。"""
    R = np.asarray(R, dtype=np.float64)
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    if abs(sy) < 1.0 - 1e-9:
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:  # 万向锁：固定 rz = 0
        rx = math.atan2(-R[1, 2], R[1, 1])
        rz = 0.0
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


def make_transform(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    """(R 3x3, t) -> 4x4 齐次矩阵；t 单位米。"""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    """4x4 齐次矩阵求逆（利用旋转正交性，避免通用求逆误差）。"""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"期望 4x4 齐次矩阵，实际 shape={T.shape}")
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def apply_transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """把 (N,3) 点集从 B 系变换到 A 系（也可传单个 (3,) 点）。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts @ np.asarray(T, dtype=np.float64)[:3, :3].T + np.asarray(T)[:3, 3]


def deproject(
    u: float,
    v: float,
    depth_mm: float,
    K: np.ndarray,
    dist: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """像素 ``(u,v)`` + 深度 ``depth_mm`` -> 相机系 3D 点（米）。

    参数
    ----
    u, v : 像素坐标（彩色图，已对齐深度）
    depth_mm : 该像素深度，单位**毫米**（>0；无效深度请调用方先过滤）
    K : 3x3 彩色内参
    dist : 可选畸变系数 ``(k1,k2,p1,p2,k3)``；给出时先做 undistortPoints，再按光轴 z 反投影。

    返回 ``(3,) float64``：``[X, Y, Z]`` 单位米，Z = depth_mm/1000。
    """
    depth_m = float(depth_mm) / 1000.0
    if not np.isfinite(depth_m) or depth_m <= 0.0:
        raise ValueError(f"depth_mm 必须为正的有限值，收到 {depth_mm!r}")
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if dist is not None:
        pts = cv2.undistortPoints(
            np.array([[[float(u), float(v)]]], dtype=np.float64), K,
            np.asarray(dist, dtype=np.float64).reshape(-1, 1))
        xn, yn = float(pts[0, 0, 0]), float(pts[0, 0, 1])
        return np.array([xn * depth_m, yn * depth_m, depth_m], dtype=np.float64)
    xn = (float(u) - K[0, 2]) / K[0, 0]
    yn = (float(v) - K[1, 2]) / K[1, 1]
    return np.array([xn * depth_m, yn * depth_m, depth_m], dtype=np.float64)


def project(
    point_C: np.ndarray, K: np.ndarray, dist: Optional[Sequence[float]] = None
) -> tuple[float, float]:
    """相机系 3D 点（米）-> 像素 ``(u,v)``；与 :func:`deproject` 互逆（含畸变时）。"""
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    pts = np.asarray(point_C, dtype=np.float64).reshape(1, 1, 3)
    if dist is not None:
        uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K,
                                  np.asarray(dist, dtype=np.float64).reshape(-1, 1))
        return float(uv[0, 0, 0]), float(uv[0, 0, 1])
    p = K @ np.asarray(point_C, dtype=np.float64).reshape(3)
    return float(p[0] / p[2]), float(p[1] / p[2])


def robot_state_to_base(state: Any) -> np.ndarray:
    """``RobotState`` -> 4x4 ``B_T_E``（末端 -> 基座），平移由 mm 转米，RPY 为 ZYX。

    只读驱动 ``drivers/piper_robot.RobotState`` 的字段：``x_mm,y_mm,z_mm,rx_deg,ry_deg,rz_deg``。
    """
    for name in ("x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"):
        if not hasattr(state, name):
            raise TypeError(f"state 缺少字段 {name}（需要 drivers.piper_robot.RobotState）")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_deg_to_matrix(float(state.rx_deg), float(state.ry_deg), float(state.rz_deg))
    T[:3, 3] = (float(state.x_mm), float(state.y_mm), float(state.z_mm))
    T[:3, 3] /= 1000.0
    return T


def to_base(T_BE: np.ndarray, T_EC: np.ndarray, point_C: np.ndarray) -> np.ndarray:
    """相机系点 -> 基座系点：``p_B = B_T_E · E_T_C · p_C``（返回 (3,) 米）。"""
    p = np.asarray(point_C, dtype=np.float64).reshape(3)
    T_BE = np.asarray(T_BE, dtype=np.float64).reshape(4, 4)
    T_EC = np.asarray(T_EC, dtype=np.float64).reshape(4, 4)
    return T_BE[:3, :3] @ (T_EC[:3, :3] @ p + T_EC[:3, 3]) + T_BE[:3, 3]


def pixel_to_base(
    u: float,
    v: float,
    depth_mm: float,
    K: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    dist: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """一站式：像素 ``(u,v)`` + 深度（mm）-> **基座系** 3D 点（米）。

    ``T_BE`` 由 :func:`robot_state_to_base` 构造（米），``T_EC`` 由 :func:`load_handeye`
    读取（相机 -> 末端，米），``K`` 用彩色内参。
    """
    return to_base(T_BE, T_EC, deproject(u, v, depth_mm, K, dist=dist))


def load_handeye(path: str | Path = "results/handeye.yaml",
                 method: Optional[str] = None) -> np.ndarray:
    """从 ``results/handeye.yaml`` 读 ``E_T_C``（相机 -> 末端）4x4，**单位米**。

    默认用文件里的 ``best_method``（当前为 ANDREFF）；``method`` 可显式指定。
    """
    import yaml  # 局部导入，避免 geometry 被当作纯数学模块时强依赖 PyYAML

    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    # 安全校验：标定文件必须属于当前机器（防止误用另一台臂的标定导致危险运动）。
    import os as _os
    _meta = data.get("meta") or {}
    _sess = str(_meta.get("session") or "")
    _home = str(__import__("pathlib").Path.home())
    if _sess and _home not in _sess and _os.environ.get("PIPER_ALLOW_FOREIGN_CALIB") != "1":
        raise RuntimeError(
            "手眼标定文件似乎属于另一台机器：" + _sess + "（当前 " + _home + "）。"
            "请使用本机重新标定，或设置 PIPER_ALLOW_FOREIGN_CALIB=1 强制放行（危险）")
    chosen = method or data.get("best_method")
    methods = data.get("methods") or {}
    if chosen not in methods:
        raise KeyError(f"{path} 中没有方法 {chosen!r}；可选: {sorted(methods)}")
    T = np.asarray(methods[chosen]["E_T_C_m"], dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"E_T_C_m 形状异常: {T.shape}")
    return T


def board_center(T_A_G: np.ndarray, cols: int = 10, rows: int = 7,
                 square: float = 0.030) -> np.ndarray:
    """棋盘（内角点 cols×rows、格长 square 米）中心在 A 系的坐标。

    内角点网格覆盖 ``[(cols-1)*square, (rows-1)*square]``，中心即半宽半高。
    """
    c = np.array([(cols - 1) * square / 2.0, (rows - 1) * square / 2.0, 0.0])
    return apply_transform(T_A_G, c).reshape(3)
