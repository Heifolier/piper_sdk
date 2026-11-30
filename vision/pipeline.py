"""统一视觉入口：一次调用给出「卫生纸 + 棋盘/箱底 + 桌面高度」的基座系定位结果。

抓取编排脚本只需依赖本模块::

    from vision.pipeline import locate_scene
    scene = locate_scene(bgr, depth_mm, K, T_BE, T_EC)
    if scene.tissue.ok:
        top = scene.tissue.top_xyz_m          # 卫生纸最高处（顶抓点），基座系米
    if scene.board.ok:
        T_BG = scene.board.T_BG               # 棋盘(箱底)在基座系 4x4，米

设计原则：**容错**。任一项检测失败时对应 ``ok=False``，不抛异常（内参错误等参数错误除外），
便于上层直接判断可用性。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from vision.config import VisionConfig, load_config
from vision import objects as objdet
from vision import targets as tgt

_LOG = logging.getLogger(__name__)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DIST: Optional[np.ndarray] = None


@dataclass
class TissueTarget:
    """卫生纸定位结果（基座系，米）。"""

    ok: bool
    top_xyz_m: Optional[tuple[float, float, float]] = None   # 包装最高处（顶抓点）
    center_px: Optional[tuple[float, float]] = None
    bbox_xywh: Optional[tuple[int, int, int, int]] = None
    score: float = 0.0


@dataclass
class BoardTarget:
    """棋盘/箱底定位结果（基座系，米）。"""

    ok: bool
    T_BG: Optional[np.ndarray] = None                        # 4x4，棋盘 -> 基座
    center_xyz_m: Optional[tuple[float, float, float]] = None
    n_corners: int = 0
    score: float = 0.0


@dataclass
class ObjectTarget:
    """通用可抓取目标（当前为灰黑色泡沫方块），基座系米。"""

    ok: bool
    top_xyz_m: Optional[tuple[float, float, float]] = None   # 顶面中心（顶抓点）
    center_px: Optional[tuple[float, float]] = None
    bbox_xywh: Optional[tuple[int, int, int, int]] = None
    size_mm: Optional[tuple[float, float, float]] = None     # 长,宽,高（mm）
    min_width_mm: Optional[float] = None                     # 夹爪开口方向最小宽度（mm）
    score: float = 0.0


@dataclass
class BoxTarget:
    """目标纸箱（容器），基座系米。"""

    ok: bool
    center_xyz_m: Optional[tuple[float, float, float]] = None  # 箱口中心
    top_z_m: Optional[float] = None                            # 箱沿/箱壁顶部 z
    inner_xywh_m: Optional[tuple[float, float, float, float]] = None  # 内口 (x_min,y_min,w,h)
    score: float = 0.0


@dataclass
class Scene:
    """一次定位的完整结果。``to_dict()`` 可直接 JSON 序列化。"""

    tissue: TissueTarget
    board: BoardTarget
    table_z_m: Optional[float] = None
    object: ObjectTarget = field(default_factory=lambda: ObjectTarget(ok=False))
    box: BoxTarget = field(default_factory=lambda: BoxTarget(ok=False))
    # ---- 额外信息（不影响上面三个必需字段）----
    box_top_z_m: Optional[float] = None               # 箱体顶部在基座系的 z（米）；不可见时 None
    tissue_dims_mm: Optional[dict[str, Any]] = None   # 长/宽/高/最小夹持宽度/是否抓得住
    depth_valid_ratio: Optional[float] = None         # 全图有效深度占比
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tissue": {
                "ok": bool(self.tissue.ok),
                "top_xyz_m": None if self.tissue.top_xyz_m is None else [float(v) for v in self.tissue.top_xyz_m],
                "center_px": None if self.tissue.center_px is None else [float(v) for v in self.tissue.center_px],
                "bbox_xywh": None if self.tissue.bbox_xywh is None else [int(v) for v in self.tissue.bbox_xywh],
                "score": float(self.tissue.score),
            },
            "board": {
                "ok": bool(self.board.ok),
                "T_BG": None if self.board.T_BG is None else np.asarray(self.board.T_BG, float).tolist(),
                "center_xyz_m": None if self.board.center_xyz_m is None
                else [float(v) for v in self.board.center_xyz_m],
                "n_corners": int(self.board.n_corners),
                "score": float(self.board.score),
            },
            "object": {
                "ok": bool(self.object.ok),
                "top_xyz_m": None if self.object.top_xyz_m is None
                else [float(v) for v in self.object.top_xyz_m],
                "center_px": None if self.object.center_px is None
                else [float(v) for v in self.object.center_px],
                "bbox_xywh": None if self.object.bbox_xywh is None
                else [int(v) for v in self.object.bbox_xywh],
                "size_mm": None if self.object.size_mm is None
                else [float(v) for v in self.object.size_mm],
                "min_width_mm": None if self.object.min_width_mm is None
                else float(self.object.min_width_mm),
                "score": float(self.object.score),
            },
            "box": {
                "ok": bool(self.box.ok),
                "center_xyz_m": None if self.box.center_xyz_m is None
                else [float(v) for v in self.box.center_xyz_m],
                "top_z_m": None if self.box.top_z_m is None else float(self.box.top_z_m),
                "inner_xywh_m": None if self.box.inner_xywh_m is None
                else [float(v) for v in self.box.inner_xywh_m],
                "score": float(self.box.score),
            },
            "table_z_m": None if self.table_z_m is None else float(self.table_z_m),
            "box_top_z_m": None if self.box_top_z_m is None else float(self.box_top_z_m),
            "tissue_dims_mm": self.tissue_dims_mm,
            "depth_valid_ratio": None if self.depth_valid_ratio is None
            else float(self.depth_valid_ratio),
            "notes": self.notes,
        }


def _default_dist() -> Optional[np.ndarray]:
    """从 ``configs/camera.yaml`` 读畸变系数（默认相机标定值）；读不到返回 None。"""
    global _DEFAULT_DIST
    if _DEFAULT_DIST is not None:
        return _DEFAULT_DIST
    path = _PROJECT_ROOT / "configs" / "camera.yaml"
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        intr = (data.get("camera") or {}).get("intrinsics") or {}
        arr = np.array([float(intr.get(k, 0.0)) for k in ("k1", "k2", "p1", "p2", "k3")])
        if np.any(arr != 0.0):
            _DEFAULT_DIST = arr
            return arr
    except (OSError, KeyError, ValueError):
        pass
    return None


def locate_scene(
    bgr: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    *,
    cfg: Optional[VisionConfig] = None,
    dist: Optional[Sequence[float]] = None,
) -> Scene:
    """一站式定位：棋盘/箱底 + 卫生纸 + 桌面高度，全部基座系（米）。**不抛检测异常**。"""
    cfg = cfg or load_config()
    dist_arr = _default_dist() if dist is None else np.asarray(dist, np.float64)
    notes: dict[str, Any] = {}
    depth_valid_ratio = float((np.asarray(depth_mm) > 0).mean()) if depth_mm is not None else None

    # ---- 棋盘/箱底（桌高与放置目标）----
    board = BoardTarget(ok=False)
    table_z: Optional[float] = None
    try:
        det = tgt.detect_board(bgr, depth_mm, K, T_BE, T_EC, cfg=cfg, dist=dist_arr)
        if det is not None and det.T_B_G is not None and det.center_B is not None:
            board = BoardTarget(ok=True, T_BG=det.T_B_G,
                                center_xyz_m=tuple(float(v) for v in det.center_B),
                                n_corners=int(det.n_visible), score=float(det.confidence))
            table_z = float(det.center_B[2])
            notes["board_source"] = det.source
            notes["board_reproj_rms_px"] = round(float(det.reproj_rms_px), 3)
        else:
            notes["board_error"] = "未检测到棋盘（整板不可见且无先验）"
    except Exception as exc:  # noqa: BLE001 - 容错：单项失败不影响整体
        _LOG.warning("棋盘检测异常: %s", exc)
        notes["board_error"] = f"{type(exc).__name__}: {exc}"

    # ---- 桌高兜底：棋盘不可用时从深度点云拟合桌面平面 ----
    if table_z is None:
        try:
            plane = tgt.estimate_table_plane(depth_mm, K, T_BE, T_EC, dist=dist_arr)
            if plane is not None:
                table_z = float(plane["table_z_m"])
                notes["table_plane"] = {k: v for k, v in plane.items()}
                notes["table_source"] = "depth_plane"
            else:
                notes["table_source"] = "unavailable"
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("桌面平面拟合异常: %s", exc)
    else:
        notes["table_source"] = "board_plane"

    # ---- 卫生纸 + 顶抓点 ----
    tissue = TissueTarget(ok=False)
    dims: Optional[dict[str, Any]] = None
    tissue_mask: Optional[np.ndarray] = None
    try:
        det_t = tgt.detect_tissue(bgr, depth_mm, cfg)
        if det_t is not None:
            tissue_mask = det_t.mask
        if det_t is None:
            notes["tissue_error"] = "颜色分割未找到卫生纸"
        else:
            grasp = tgt.suggest_top_grasp(det_t, depth_mm, K, T_BE, T_EC, cfg=cfg,
                                          dist=dist_arr, table_z_m=table_z)
            if grasp is None:
                notes["tissue_error"] = "mask 内有效深度不足，无法 3D 定位"
            elif grasp.score < cfg.tissue.min_score:
                notes["tissue_error"] = f"置信度过低: {grasp.score:.2f}"
            else:
                tissue = TissueTarget(ok=True, top_xyz_m=tuple(float(v) for v in grasp.target_xyz),
                                      center_px=(float(grasp.center_px[0]), float(grasp.center_px[1])),
                                      bbox_xywh=det_t.bbox, score=float(grasp.score))
                notes["grasp"] = grasp.as_dict()
                dims = tgt.estimate_tissue_dims(det_t, depth_mm, K, T_BE, T_EC, table_z, dist_arr)
                # 几何合理性检查：宽度/高度明显不像一包卫生纸 -> 判为误检（如棕色纸箱）
                if dims is not None and (dims["min_width_mm"] < 20.0
                                         or dims["length_mm"] > 500.0
                                         or dims["height_mm"] > 400.0):
                    notes["tissue_reject"] = f"几何不合理，疑似误检: {dims}"
                    tissue = TissueTarget(ok=False)
                    dims = None
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("卫生纸检测异常: %s", exc)
        notes["tissue_error"] = f"{type(exc).__name__}: {exc}"

    # ---- 目标容器（棕色纸箱）与可抓取目标（灰黑泡沫方块）：基座系点云只反投影一次 ----
    box_target = BoxTarget(ok=False)
    object_target = ObjectTarget(ok=False)
    box_top_z: Optional[float] = None
    base = None
    if table_z is not None:
        try:
            base = objdet.build_base_map(depth_mm, K, T_BE, T_EC, dist_arr)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("基座系点云构建异常: %s", exc)
    box_mask: Optional[np.ndarray] = None
    if base is not None:
        try:
            box_det = objdet.detect_box_target(bgr, base, table_z, cfg)
            if box_det is not None and box_det["score"] >= cfg.box_target.min_score:
                box_target = BoxTarget(ok=True, center_xyz_m=box_det["center_xyz_m"],
                                       top_z_m=float(box_det["top_z_m"]),
                                       inner_xywh_m=box_det["inner_xywh_m"],
                                       score=float(box_det["score"]))
                box_top_z = float(box_det["top_z_m"])
                box_mask = box_det["mask"]
                notes["box"] = {k: v for k, v in box_det.items() if k != "mask"}
            else:
                notes["box_error"] = "未检测到棕色纸箱"
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("纸箱检测异常: %s", exc)
            notes["box_error"] = f"{type(exc).__name__}: {exc}"
        try:
            obj_det = objdet.detect_foam_block(bgr, base, table_z, cfg, box_mask=box_mask)
            if obj_det is not None and obj_det["score"] >= cfg.object.min_score:
                object_target = ObjectTarget(
                    ok=True, top_xyz_m=obj_det["top_xyz_m"], center_px=obj_det["center_px"],
                    bbox_xywh=obj_det["bbox_xywh"], size_mm=obj_det["size_mm"],
                    min_width_mm=float(obj_det["min_width_mm"]), score=float(obj_det["score"]))
                notes["object"] = {k: v for k, v in obj_det.items() if k != "mask"}
            else:
                notes["object_error"] = "未检测到可抓取方块"
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("方块检测异常: %s", exc)
            notes["object_error"] = f"{type(exc).__name__}: {exc}"


    if table_z is not None:
        notes["table_z_m"] = round(float(table_z), 4)
    return Scene(tissue=tissue, board=board, table_z_m=table_z, box_top_z_m=box_top_z,
                 tissue_dims_mm=dims, depth_valid_ratio=depth_valid_ratio, notes=notes,
                 object=object_target, box=box_target)
