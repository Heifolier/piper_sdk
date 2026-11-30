"""标定求解配置（configs/calibration.yaml）与默认值。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "calibration.yaml"


class ConfigError(RuntimeError):
    """配置文件缺失/格式错误。"""


@dataclass
class BoardConfig:
    cols: int = 10  # 内角点列数
    rows: int = 7  # 内角点行数
    square_m: float = 0.030  # 方格边长（米）

    @property
    def size(self) -> tuple[int, int]:
        return int(self.cols), int(self.rows)


@dataclass
class SolverConfig:
    rpy_convention: str = "zyx"  # zyx: R=Rz(rz)@Ry(ry)@Rx(rx)（roll-pitch-yaw）；xyz 可选
    pose_length_unit: str = "mm"  # samples 中无单位后缀的平移按此解释
    pose_angle_unit: str = "deg"  # samples 中无单位后缀的角度按此解释
    pnp_methods: list[str] = field(default_factory=lambda: ["IPPE", "ITERATIVE"])
    handeye_methods: list[str] = field(
        default_factory=lambda: ["TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"]
    )
    reproj_reject_px: float = 5.0  # 重投影误差超过该值的样本不参与解算
    min_samples: int = 3
    auto_repair_order: bool = True  # 自动修复角点顺序 180° 不一致
    repair_rot_deg: float = 60.0  # 判定顺序异常的角度阈值
    repair_trans_mm: float = 20.0  # 判定顺序异常的平移阈值


@dataclass
class ValidationConfig:
    holdout_stride: int = 5  # 每隔 stride 个样本取 1 个作验证集
    holdout_ids: list[Any] = field(default_factory=list)  # 显式验证样本 id/seq


@dataclass
class ThresholdConfig:
    consistency_trans_std_mm: float = 3.0
    consistency_rot_std_deg: float = 0.5
    holdout_trans_err_mm: float = 5.0
    holdout_rot_err_deg: float = 1.0


@dataclass
class OutputConfig:
    results_dir: str = "results"


@dataclass
class CalibrationConfig:
    board: BoardConfig = field(default_factory=BoardConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _merge_dataclass(obj: Any, data: dict[str, Any]) -> None:
    """把 dict 合并进配置 dataclass（未知键忽略）。"""
    if not isinstance(data, dict):
        return
    for key, value in data.items():
        if not hasattr(obj, key):
            continue
        cur = getattr(obj, key)
        if hasattr(cur, "__dataclass_fields__") and isinstance(value, dict):
            _merge_dataclass(cur, value)
        elif value is not None:
            setattr(obj, key, value)


def load_config(path: str | Path | None = None) -> CalibrationConfig:
    """读取 YAML 配置；未显式给 path 时读默认配置，若默认文件缺失用内置默认值。"""
    cfg = CalibrationConfig()
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        if path is not None:
            raise ConfigError(f"配置文件不存在: {cfg_path}")
        return cfg
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件 YAML 解析失败: {cfg_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"配置文件顶层必须是映射: {cfg_path}")
    _merge_dataclass(cfg, raw)
    return cfg
