"""RGB-D 视觉链路：像素→基座三维定位、棋盘/箱体与卫生纸检测。

模块划分：
- :mod:`vision.geometry`  坐标变换（像素/相机系/基座系，RPY ZYX）
- :mod:`vision.chessboard` 棋盘检测与 PnP、标定会话给出的棋盘先验
- :mod:`vision.targets`   卫生纸分割 + 顶抓点、棋盘/箱底在位姿
- :mod:`vision.pipeline`  统一入口 ``locate_scene()``（抓取编排唯一依赖）
- :mod:`vision.config`    ``configs/vision.yaml`` 参数
"""
from __future__ import annotations

from vision.geometry import (  # noqa: F401
    apply_transform,
    board_center,
    deproject,
    invert_transform,
    load_handeye,
    make_transform,
    matrix_to_rpy_deg,
    pixel_to_base,
    project,
    robot_state_to_base,
    rpy_deg_to_matrix,
    to_base,
)
from vision.pipeline import BoardTarget, Scene, TissueTarget, locate_scene  # noqa: F401

__all__ = [
    "apply_transform", "board_center", "deproject", "invert_transform", "load_handeye",
    "make_transform", "matrix_to_rpy_deg", "pixel_to_base", "project", "robot_state_to_base",
    "rpy_deg_to_matrix", "to_base", "BoardTarget", "Scene", "TissueTarget", "locate_scene",
]
