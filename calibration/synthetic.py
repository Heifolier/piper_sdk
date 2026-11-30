"""合成数据生成：用于无硬件自检（``--selftest``）。

生成方式：
1. 给定已知 ``E_T_C``（相机在末端系）、固定棋盘位姿 ``B_T_G``；
2. 在相机前方随机生成物理合理的棋盘在相机系位姿 ``C_T_G``；
3. 反解 ``B_T_E = B_T_G @ inv(C_T_G) @ inv(E_T_C)`` 得到机械臂末端位姿，
   再用配置的 RPY 约定转成 robot.end_pose（mm / deg）；
4. 用内参投影 70 个物点得到角点（可加像素噪声），写成 samples.json 风格记录。

另提供 :func:`render_board_image` 用透视投影绘制棋盘图，供 ``chessboard.detect`` 测试。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from . import chessboard
from .config import CalibrationConfig, load_config
from .transforms import (
    invert_transform,
    make_transform,
    matrix_to_rpy,
    rpy_to_matrix,
    split_transform,
)

DEFAULT_IMAGE_SIZE: tuple[int, int] = (640, 480)
DEFAULT_K: np.ndarray = np.array(
    [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64
)


@dataclass
class SyntheticDataset:
    """一份合成标定数据 + 真值。"""

    E_T_C: np.ndarray
    B_T_G: np.ndarray
    K: np.ndarray
    dist: np.ndarray
    samples: list[dict[str, Any]]
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    board: dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return len(self.samples)


def _rand_rotation(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    """随机旋转矩阵（轴角，各分量均匀采样）。"""
    axis_angle = np.deg2rad(rng.uniform(-max_deg, max_deg, size=3))
    return cv2.Rodrigues(axis_angle)[0]


def _sheet_corners(cols: int, rows: int, square: float) -> np.ndarray:
    """棋盘纸四角（物体系，含内角点外一圈方格边）。"""
    return np.array(
        [
            [-square, -square, 0.0],
            [cols * square, -square, 0.0],
            [cols * square, rows * square, 0.0],
            [-square, rows * square, 0.0],
        ],
        dtype=np.float64,
    )


def _project(objp: np.ndarray, T_CG: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    R, t = split_transform(T_CG)
    rvec = cv2.Rodrigues(R)[0]
    proj, _ = cv2.projectPoints(objp.reshape(-1, 1, 3), rvec, t, K, dist)
    return proj.reshape(-1, 2)


def random_camera_pose(
    rng: np.random.Generator,
    K: np.ndarray,
    cols: int,
    rows: int,
    square: float,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    margin_px: float = 15.0,
    max_tilt_deg: float = 20.0,
    z_range: tuple[float, float] = (0.32, 0.46),
    xy_range_m: float = 0.03,
) -> np.ndarray:
    """随机生成一块完整落在视野内的棋盘位姿 ``C_T_G``（板面无离面翻转、z>0）。"""
    width, height = image_size
    center = np.array([(cols - 1) * 0.5 * square, (rows - 1) * 0.5 * square, 0.0])
    sheet = _sheet_corners(cols, rows, square)
    for _ in range(2000):
        R = _rand_rotation(rng, max_tilt_deg)
        z = rng.uniform(*z_range)
        t = -R @ center + np.array(
            [rng.uniform(-xy_range_m, xy_range_m), rng.uniform(-xy_range_m, xy_range_m), z]
        )
        T = make_transform(R, t)
        pts_cam = sheet @ R.T + t
        if np.any(pts_cam[:, 2] <= 0.15):
            continue
        uv = _project(sheet, T, K, np.zeros(5))
        if (
            uv[:, 0].min() >= margin_px
            and uv[:, 0].max() <= width - margin_px
            and uv[:, 1].min() >= margin_px
            and uv[:, 1].max() <= height - margin_px
        ):
            return T
    raise RuntimeError("无法生成可见的随机棋盘位姿（请放宽 margin / z_range）")


def make_synthetic_dataset(
    n_samples: int = 18,
    noise_px: float = 0.0,
    seed: int = 7,
    config: CalibrationConfig | None = None,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    E_T_C: np.ndarray | None = None,
    B_T_G: np.ndarray | None = None,
    K: np.ndarray | None = None,
) -> SyntheticDataset:
    """构造合成标定数据（默认 18 个样本，真值 E_T_C 已知）。"""
    cfg = config or load_config()
    rng = np.random.default_rng(seed)
    cols, rows = cfg.board.cols, cfg.board.rows
    square = float(cfg.board.square_m)
    image_size = (int(image_size[0]), int(image_size[1]))
    if K is None:
        K = DEFAULT_K.copy()
        K[0, 2] = image_size[0] / 2.0
        K[1, 2] = image_size[1] / 2.0
    dist = np.zeros(5, dtype=np.float64)

    if E_T_C is None:
        # 典型腕部相机：在主点附近，z 向末端前方约 10cm
        E_T_C = make_transform(
            rpy_to_matrix(*np.deg2rad([3.0, -5.0, 8.0]), cfg.solver.rpy_convention),
            [0.04, 0.01, 0.10],
        )
    if B_T_G is None:
        B_T_G = make_transform(
            rpy_to_matrix(*np.deg2rad([180.0, 0.0, 15.0]), cfg.solver.rpy_convention),
            [0.45, 0.0, 0.05],
        )
    objp = chessboard.object_points(square, (cols, rows))

    samples: list[dict[str, Any]] = []
    for seq in range(n_samples):
        T_CG = random_camera_pose(rng, K, cols, rows, square, image_size)
        T_BE = B_T_G @ invert_transform(T_CG) @ invert_transform(E_T_C)
        corners = _project(objp, T_CG, K, dist)
        if noise_px > 0:
            corners = corners + rng.normal(0.0, float(noise_px), corners.shape)
        corners = corners.astype(np.float32)

        R_BE, t_BE = split_transform(T_BE)
        rpy = matrix_to_rpy(R_BE, cfg.solver.rpy_convention)  # 弧度
        rpy_deg = np.rad2deg(rpy)
        joints = rng.uniform(-120.0, 120.0, size=6)
        rec: dict[str, Any] = {
            "seq": seq,
            "id": f"synth{seq:03d}",
            "host_ns": int(seq * 100_000_000),
            "image": f"keyframes/images/{seq:06d}.jpg",
            "corners": corners.reshape(-1, 2).tolist(),
            "robot": {
                "joints_deg": [round(float(v), 6) for v in joints],
                "host_ns": int(seq * 100_000_000),
                "end_pose": {
                    "x_mm": float(t_BE[0] * 1000.0),
                    "y_mm": float(t_BE[1] * 1000.0),
                    "z_mm": float(t_BE[2] * 1000.0),
                    "rx_deg": float(rpy_deg[0]),
                    "ry_deg": float(rpy_deg[1]),
                    "rz_deg": float(rpy_deg[2]),
                },
            },
            "quality": {"reproj_px": None, "focus": None},
            "sync_dt_ms": float(rng.uniform(0.0, 2.0)),
        }
        samples.append(rec)

    return SyntheticDataset(
        E_T_C=E_T_C,
        B_T_G=B_T_G,
        K=K,
        dist=dist,
        samples=samples,
        image_size=image_size,
        board={"cols": cols, "rows": rows, "square_m": square},
    )


def write_synthetic_session(
    session_dir: str | Path,
    dataset: SyntheticDataset,
    config: CalibrationConfig | None = None,
) -> Path:
    """把合成数据写成 CONTRACT 第 3 节的 session 目录（一半用 corners_file）。"""
    root = Path(session_dir)
    (root / "keyframes" / "corners").mkdir(parents=True, exist_ok=True)
    (root / "keyframes" / "images").mkdir(parents=True, exist_ok=True)
    (root / "raw").mkdir(parents=True, exist_ok=True)

    intrinsics = {
        "width": int(dataset.image_size[0]),
        "height": int(dataset.image_size[1]),
        "fx": float(dataset.K[0, 0]),
        "fy": float(dataset.K[1, 1]),
        "cx": float(dataset.K[0, 2]),
        "cy": float(dataset.K[1, 2]),
        "distortion_model": "None",
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "k3": 0.0,
    }
    with open(root / "camera_intrinsics.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(intrinsics, fh, allow_unicode=True, sort_keys=False)
    metadata = {
        "created_at": "synthetic",
        "camera": {"model": "synthetic", "serial": "0", "intrinsics": intrinsics},
        "robot": {"can": "can0", "units": {"pose": "mm/deg"}},
        "board": dataset.board,
        "notes": "synthetic selftest data",
    }
    with open(root / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)

    records: list[dict[str, Any]] = []
    for idx, sample in enumerate(dataset.samples):
        rec = json.loads(json.dumps(sample))
        corners = np.asarray(rec.pop("corners"), dtype=np.float64)
        if idx % 2 == 0:  # 偶数样本走 corners_file 路径，检验两种读取方式
            corners_name = f"{idx:06d}.json"
            with open(root / "keyframes" / "corners" / corners_name, "w", encoding="utf-8") as fh:
                json.dump(
                    {"image": rec.get("image", ""), "corners": corners.tolist()},
                    fh,
                    ensure_ascii=False,
                )
            rec["corners_file"] = f"keyframes/corners/{corners_name}"
        else:
            rec["corners"] = corners.tolist()
        records.append(rec)
    with open(root / "keyframes" / "samples.json", "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=1)
    return root


def render_board_image(
    T_CG: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    board: dict[str, Any] | None = None,
    dist: np.ndarray | None = None,
) -> np.ndarray:
    """用透视投影把棋盘画成合成图（白底黑格，含板外一圈方格）。

    板面物点约定与 :func:`calibration.chessboard.object_points` 一致：
    方格 (si, sj) 覆盖 ``x∈[(sj-1)s, sj*s], y∈[(si-1)s, si*s]``，``(si+sj)%2==0`` 为黑。
    """
    board = board or {"cols": 10, "rows": 7, "square_m": 0.030}
    cols, rows = int(board["cols"]), int(board["rows"])
    square = float(board["square_m"])
    width, height = int(image_size[0]), int(image_size[1])
    dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64)
    R, t = split_transform(T_CG)
    img = np.full((height, width), 255, dtype=np.uint8)
    for si in range(rows + 1):
        for sj in range(cols + 1):
            if (si + sj) % 2 == 1:
                continue
            x0, x1 = (sj - 1) * square, sj * square
            y0, y1 = (si - 1) * square, si * square
            quad = np.array(
                [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]],
                dtype=np.float64,
            )
            pts_cam = quad @ R.T + t
            if np.any(pts_cam[:, 2] <= 0):
                continue
            rvec = cv2.Rodrigues(R)[0]
            uv, _ = cv2.projectPoints(quad.reshape(-1, 1, 3), rvec, t, K, dist)
            cv2.fillConvexPoly(img, np.round(uv.reshape(-1, 2)).astype(np.int32), 0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
