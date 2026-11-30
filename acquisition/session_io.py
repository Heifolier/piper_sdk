"""session 读写辅助：rgb 索引、内参加载、keyframes/ 落盘。

单独成文件以保持 keyframe_selector.py 精简（<500 行）。
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import yaml

from acquisition import fakes
from acquisition.recorder import Recorder

if TYPE_CHECKING:
    from acquisition.keyframe_selector import Candidate, FrameRecord as _FrameRecord  # noqa: F401


@dataclass(frozen=True)
class FrameRecord:
    """raw/rgb_index.csv 中的一行。"""

    seq: int
    host_ns: int
    filename: str


def read_rgb_index(session_dir: str | Path) -> list[FrameRecord]:
    """读取 raw/rgb_index.csv。"""
    path = Path(session_dir) / "raw" / "rgb_index.csv"
    records: list[FrameRecord] = []
    if not path.exists():
        return records
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                records.append(FrameRecord(int(row["seq"]), int(row["host_ns"]), row["filename"]))
            except (KeyError, ValueError, TypeError):
                continue
    return records


def load_intrinsics(session_dir: str | Path):  # noqa: ANN201 - 返回驱动 dataclass 或 None
    """读取 camera_intrinsics.yaml，构造 CameraIntrinsics；不存在返回 None。"""
    path = Path(session_dir) / "camera_intrinsics.yaml"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    try:  # 优先真实驱动类型
        from drivers.orbbec_camera import CameraIntrinsics  # type: ignore
    except Exception:  # noqa: BLE001
        from acquisition.fakes import CameraIntrinsics  # 兜底
    try:
        return CameraIntrinsics(
            width=int(data["width"]), height=int(data["height"]),
            fx=float(data["fx"]), fy=float(data["fy"]),
            cx=float(data["cx"]), cy=float(data["cy"]),
            distortion_model=str(data.get("distortion_model", "None")),
            k1=float(data.get("k1", 0.0)), k2=float(data.get("k2", 0.0)),
            p1=float(data.get("p1", 0.0)), p2=float(data.get("p2", 0.0)),
            k3=float(data.get("k3", 0.0)), raw=dict(data),
        )
    except (KeyError, TypeError, ValueError) as exc:
        print(f"[keyframe_selector] 警告: 内参文件解析失败({exc})，退化为无视差模型")
        return None


def write_keyframes(selected: Sequence["Candidate"], session_dir: str | Path,
                    config: dict) -> int:
    """重写 keyframes/（images/ corners/ samples.json），返回写出的样本数。"""
    session = Path(session_dir)
    board = config["board"]
    kf_dir = session / "keyframes"
    images_dir = kf_dir / "images"
    corners_dir = kf_dir / "corners"
    images_dir.mkdir(parents=True, exist_ok=True)
    corners_dir.mkdir(parents=True, exist_ok=True)
    # 自动筛选拥有 keyframes/ 的最终内容，先清理上一次结果
    for pattern in ("*.jpg", "*.png"):
        for old in images_dir.glob(pattern):
            old.unlink()
    for old in corners_dir.glob("*.json"):
        old.unlink()
    samples_path = kf_dir / "samples.json"
    if samples_path.exists():
        samples_path.unlink()

    recorder = Recorder(
        session, board_cols=int(board["cols"]), board_rows=int(board["rows"]),
        square_m=float(board["square_m"]), preview=False,
    ).open()
    written = 0
    try:
        for cand in sorted(selected, key=lambda item: item.seq):
            bgr = cv2.imread(str(cand.image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"[keyframe_selector] 警告: 关键帧图像丢失 {cand.image_path}")
                continue
            frame = fakes.make_camera_frame(bgr, cand.host_ns, 0, cand.seq)
            recorder.save_keyframe(
                frame, cand.robot, cand.corners, cand.quality, cand.sync_dt_ms, seq=cand.seq)
            written += 1
    finally:
        recorder.close()
    return written
