"""视觉配置：``configs/vision.yaml`` 的加载与参数校验。

所有可调参数集中在这里，检测/定位流程只读配置、不写死常量。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class BoardConfig:
    """棋盘（箱底）检测参数。"""

    cols: int = 10                       # 内角点列数
    rows: int = 7                        # 内角点行数
    square_m: float = 0.030              # 方格边长（米）
    corner_window: int = 11              # cornerSubPix 搜索窗（像素，先验误差可达 ~8px）
    max_shift_px: float = 10.0           # 角点精化允许的最大位移（像素）
    min_contrast: float = 15.0           # 黑白对角反差阈值（0~255）
    ransac_px: float = 2.0               # PnP RANSAC 重投影阈值（像素）
    min_corners: int = 8                 # 至少多少可见内角点才算检测成功
    refine_passes: int = 2               # 先验引导检测迭代次数（用上一次结果做下一次初值）
    prior_session: str = "data/sessions/session_20261126_1750"  # 基座系棋盘先验来源
    use_prior: bool = True               # 全板检测失败时是否启用先验引导
    min_score: float = 0.25              # 低于该置信度的结果置 ok=False


@dataclass
class TissueConfig:
    """卫生纸（白色包装物体）颜色分割与顶抓点参数。"""

    hsv_h_min: int = 28                  # HSV 色相下限（绿色）
    hsv_h_max: int = 100                 # HSV 色相上限
    s_min: int = 70                      # 饱和度下限
    v_min: int = 120                     # 亮度下限
    morph_kernel: int = 7                # 开/闭运算核尺寸
    min_area_px: int = 1200              # 最小连通域面积（像素）
    max_area_frac: float = 0.45          # 最大面积占比（超过视为误检）
    top_quantile: float = 0.25           # 取 mask 内深度最小（最高）的该比例像素作顶抓点
    min_valid_depth_frac: float = 0.25   # mask 内有效深度占比下限
    min_score: float = 0.30              # 低于该置信度置 ok=False


@dataclass
class BoxConfig:
    """箱体（纸箱）顶部高度估计参数：找「明显高于桌面且不平整」的连通域。"""

    min_height_mm: float = 10.0       # 高于桌面多少毫米才算箱体（排除棋盘/桌面）
    max_height_mm: float = 400.0      # 上限（排除远处背景/机械臂）
    min_area_px: int = 2500           # 连通域最小面积
    exclude_bottom_rows: int = 70     # 图像底部这么多行属于腕部夹爪/前景，排除
    min_mean_depth_mm: float = 150.0  # 连通域平均深度下限（排除贴相机的前景）
    tissue_dilate_px: int = 21        # 排除卫生纸 mask 的膨胀量
    top_percentile: float = 98.0      # 箱体顶面高度取该百分位
    min_score: float = 0.2


@dataclass
class ObjectConfig:
    """通用可抓取目标（当前为灰黑色泡沫方块）的颜色/形态/深度参数。"""

    name: str = "foam_block"
    s_max: int = 70              # 饱和度上限（灰色/黑色 -> 低饱和）
    v_min: int = 35              # 亮度下限（排除纯黑阴影）
    v_max: int = 165             # 亮度上限（白桌面 V≈180 被排除）
    morph_kernel: int = 7
    min_area_px: int = 700
    max_area_frac: float = 0.25
    min_height_mm: float = 12.0  # 顶面高于桌面（确认是物体而不是阴影/桌面）
    max_height_mm: float = 180.0
    max_aspect: float = 2.6      # minAreaRect 长短边比上限（方块/长方体）
    min_width_mm: float = 25.0   # 短边下限（排除夹爪细长条/边缘碎片）
    exclude_bottom_rows: int = 90  # 底部为腕部夹爪前景
    min_mean_depth_mm: float = 140.0
    box_exclude_dilate_px: int = 15  # 排除纸箱区域（目标在箱外桌面）
    min_score: float = 0.25


@dataclass
class BoxTargetConfig:
    """目标纸箱（棕色瓦楞箱）检测参数。"""

    h_min: int = 8               # 棕色 HSV 色相范围
    h_max: int = 32
    s_min: int = 35
    v_min: int = 35
    v_max: int = 140
    morph_kernel: int = 9
    min_area_px: int = 6000
    min_height_mm: float = 40.0  # 箱壁高下限：低于此值说明没看到箱沿（不是有效纸箱）
    top_band_mm: float = 15.0    # 距箱顶该范围内视为「箱沿」点（用于估计内口）
    wall_thickness_mm: float = 12.0  # 估计箱壁厚度（内口范围 = 外框缩小 2×壁厚）
    assumed_depth_m: float = 0.20    # 箱体被截断/低视角时假设的箱深（用于估计箱口中心）
    min_score: float = 0.2


@dataclass
class GraspConfig:
    """顶抓点与抓取位姿建议参数。"""

    approach: str = "top"                # 顶抓
    z_offset_m: float = 0.0              # 顶抓点沿基座 z 的附加偏移（米，预留给抓取模块）
    use_current_rpy: bool = True         # True: 建议 RPY 沿用当前末端姿态；False: 用固定值
    fixed_rpy_deg: tuple[float, float, float] = (-180.0, 0.0, -90.0)  # 垂直向下顶抓的固定 RPY


@dataclass
class VisionConfig:
    board: BoardConfig = field(default_factory=BoardConfig)
    tissue: TissueConfig = field(default_factory=TissueConfig)
    grasp: GraspConfig = field(default_factory=GraspConfig)
    box: BoxConfig = field(default_factory=BoxConfig)
    object: ObjectConfig = field(default_factory=ObjectConfig)
    box_target: BoxTargetConfig = field(default_factory=BoxTargetConfig)
    path: Optional[str] = None


def _merge(dc: Any, data: dict[str, Any]) -> None:
    for key, value in (data or {}).items():
        if not hasattr(dc, key):
            continue
        cur = getattr(dc, key)
        if isinstance(cur, tuple) and isinstance(value, (list, tuple)):
            setattr(dc, key, tuple(float(v) for v in value))
        elif isinstance(cur, bool):
            setattr(dc, key, bool(value))
        elif isinstance(cur, int) and not isinstance(cur, bool):
            setattr(dc, key, int(value))
        elif isinstance(cur, float):
            setattr(dc, key, float(value))
        else:
            setattr(dc, key, value)


def load_config(path: Optional[str | Path] = None) -> VisionConfig:
    """读取 ``configs/vision.yaml``；文件不存在时返回默认配置。"""
    cfg = VisionConfig()
    p = Path(path) if path else _PROJECT_ROOT / "configs" / "vision.yaml"
    if not p.is_file():
        return cfg
    import yaml
    with open(p, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    _merge(cfg.board, data.get("board") or {})
    _merge(cfg.tissue, data.get("tissue") or {})
    _merge(cfg.grasp, data.get("grasp") or {})
    _merge(cfg.box, data.get("box") or {})
    _merge(cfg.object, data.get("object") or {})
    _merge(cfg.box_target, data.get("box_target") or {})
    cfg.path = str(p)
    # 相对路径按工程根解析
    if cfg.board.prior_session and not Path(cfg.board.prior_session).is_absolute():
        cand = _PROJECT_ROOT / cfg.board.prior_session
        if cand.exists():
            cfg.board.prior_session = str(cand)
    return cfg
