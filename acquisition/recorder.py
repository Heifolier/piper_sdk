"""session 录制落盘（CONTRACT 第 3 节目录结构）。

设计要点：
- 原始数据优先：每帧 RGB 以 JPEG q95 原样落盘，并追加到 CSV 索引。
- CSV 每写一行立即 flush，配合 try/finally，Ctrl-C / 异常退出也不会留下半截行。
- `keyframes/samples.json` 每次变化都用「临时文件 + os.replace」原子替换。
- 机械臂样本单独按 `host_ns` 去重追加，不依赖图像帧率（保留 200 Hz 原始采样）。
"""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np
import yaml

if TYPE_CHECKING:  # 仅用于类型标注，避免驱动未落地时无法导入
    from drivers.orbbec_camera import CameraFrame, CameraIntrinsics
    from drivers.piper_robot import RobotState

# 契约固定的 CSV 表头（不要改字段名）
_RGB_INDEX_HEADER = ["seq", "host_ns", "dev_ts_us", "filename"]
_JOINT_HEADER = ["seq", "host_ns", "j1_deg", "j2_deg", "j3_deg",
                 "j4_deg", "j5_deg", "j6_deg", "gripper_mm"]
_POSE_HEADER = ["seq", "host_ns", "x_mm", "y_mm", "z_mm",
                "rx_deg", "ry_deg", "rz_deg", "ctrl_mode", "arm_status", "motion_status"]


def intrinsics_to_dict(intr: "CameraIntrinsics") -> dict:
    """把 CameraIntrinsics 转成契约要求的扁平字典。"""
    return {
        "width": int(intr.width),
        "height": int(intr.height),
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "cx": float(intr.cx),
        "cy": float(intr.cy),
        "distortion_model": str(getattr(intr, "distortion_model", "None")),
        "k1": float(getattr(intr, "k1", 0.0)),
        "k2": float(getattr(intr, "k2", 0.0)),
        "p1": float(getattr(intr, "p1", 0.0)),
        "p2": float(getattr(intr, "p2", 0.0)),
        "k3": float(getattr(intr, "k3", 0.0)),
    }


class Recorder:
    """把相机帧 / 机械臂样本 / 关键帧写入 session 目录。"""

    def __init__(self, session_dir: str | Path, *, board_cols: int = 10, board_rows: int = 7,
                 square_m: float = 0.030, camera_model: str = "", camera_serial: str = "",
                 robot_can: str = "can0", notes: str = "", preview: bool = True,
                 preview_fps: float = 15.0, jpeg_quality: int = 95) -> None:
        self.session_dir = Path(session_dir)
        self.raw_dir = self.session_dir / "raw"
        self.rgb_dir = self.raw_dir / "rgb"
        self.kf_dir = self.session_dir / "keyframes"
        self.cols = int(board_cols)
        self.rows = int(board_rows)
        self.square_m = float(square_m)
        self.camera_model = camera_model
        self.camera_serial = camera_serial
        self.robot_can = robot_can
        self.notes = notes
        self.preview_enabled = bool(preview)
        self.preview_fps = float(preview_fps)
        self.jpeg_quality = int(jpeg_quality)

        self._opened = False
        self._recording = False
        self._seq = 0                 # 全局帧序号（录制帧与手动关键帧共用，保证唯一）
        self._recorded_frames = 0
        self._kf_count = 0
        self._robot_seq = 0
        self._last_robot_ns = 0
        self._samples: list[dict] = []
        self._intrinsics: dict | None = None
        self._rgb_handle: object | None = None
        self._joint_handle: object | None = None
        self._pose_handle: object | None = None
        self._rgb_writer: csv.writer | None = None
        self._joint_writer: csv.writer | None = None
        self._pose_writer: csv.writer | None = None
        self._preview_writer: cv2.VideoWriter | None = None
        self._preview_size = (0, 0)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def open(self) -> "Recorder":
        """创建目录与 CSV 表头（幂等）。内参可在相机 start() 后补写。"""
        if self._opened:
            return self
        self.rgb_dir.mkdir(parents=True, exist_ok=True)
        (self.kf_dir / "images").mkdir(parents=True, exist_ok=True)
        (self.kf_dir / "corners").mkdir(parents=True, exist_ok=True)

        self._rgb_handle = open(self.raw_dir / "rgb_index.csv", "a", encoding="utf-8", newline="")
        self._joint_handle = open(self.raw_dir / "joint_states.csv", "a", encoding="utf-8", newline="")
        self._pose_handle = open(self.raw_dir / "end_effector_poses.csv", "a", encoding="utf-8", newline="")
        self._rgb_writer = csv.writer(self._rgb_handle)
        self._joint_writer = csv.writer(self._joint_handle)
        self._pose_writer = csv.writer(self._pose_handle)
        # 空文件才写表头，支持同目录续写
        for handle, writer, header in (
            (self._rgb_handle, self._rgb_writer, _RGB_INDEX_HEADER),
            (self._joint_handle, self._joint_writer, _JOINT_HEADER),
            (self._pose_handle, self._pose_writer, _POSE_HEADER),
        ):
            if handle.tell() == 0:  # type: ignore[union-attr]
                writer.writerow(header)
                handle.flush()  # type: ignore[union-attr]
        self._opened = True
        return self

    def set_intrinsics(self, intrinsics: "CameraIntrinsics") -> None:
        """写入 camera_intrinsics.yaml 与 metadata.json（相机启动后调用）。"""
        self._intrinsics = intrinsics_to_dict(intrinsics)
        with open(self.session_dir / "camera_intrinsics.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(self._intrinsics, handle, allow_unicode=True, sort_keys=False)
        self._write_metadata()

    def _write_metadata(self) -> None:
        meta = {
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "camera": {
                "model": self.camera_model,
                "serial": self.camera_serial,
                "intrinsics": self._intrinsics or {},
            },
            "robot": {
                "can": self.robot_can,
                "units": {
                    "joints": "deg",
                    "pose_translation": "mm",
                    "pose_rotation": "deg",
                    "gripper": "mm",
                },
            },
            "board": {"cols": self.cols, "rows": self.rows, "square_m": self.square_m},
            "notes": self.notes,
        }
        self._atomic_write_json(self.session_dir / "metadata.json", meta)

    def start_recording(self) -> None:
        """开始连续录制（每次开始前清空旧预览，避免多段混在一个 mp4）。"""
        if not self._opened:
            self.open()
        if self._recording:
            return
        if self.preview_enabled:
            self._open_preview()
        self._recording = True

    def stop_recording(self) -> None:
        """停止连续录制并落盘（幂等）。"""
        if self._recording:
            self._recording = False
        self._release_preview()
        self.flush()

    def close(self) -> None:
        """异常安全关闭：停录、写 samples.json、flush/关闭全部句柄（幂等）。"""
        try:
            self.stop_recording()
            if self._samples:
                self.write_samples()
        finally:
            for handle in (self._rgb_handle, self._joint_handle, self._pose_handle):
                if handle is not None:
                    try:
                        handle.flush()
                        handle.close()
                    except Exception:  # noqa: BLE001 - 关闭阶段不再抛错
                        pass
            self._rgb_handle = self._joint_handle = self._pose_handle = None
            self._rgb_writer = self._joint_writer = self._pose_writer = None
            self._opened = False
            self._recording = False

    def flush(self) -> None:
        """立即把 CSV 缓冲刷到磁盘。"""
        for handle in (self._rgb_handle, self._joint_handle, self._pose_handle):
            if handle is not None:
                try:
                    handle.flush()
                except Exception:  # noqa: BLE001
                    pass

    def __enter__(self) -> "Recorder":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001 - context manager 协议
        self.close()

    # ------------------------------------------------------------------
    # 录制
    # ------------------------------------------------------------------
    def record_frame(self, frame: "CameraFrame", robot_state: "RobotState | None" = None) -> int | None:
        """录制一帧（未在录制中则直接返回 None），返回帧序号。"""
        if not self._opened:
            self.open()
        if not self._recording:
            return None
        seq = self._seq
        self._seq += 1
        rel_path = f"raw/rgb/{seq:06d}.jpg"
        abs_path = self.session_dir / rel_path
        ok = cv2.imwrite(str(abs_path), frame.bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            raise RuntimeError(f"写入图像失败: {abs_path}")
        assert self._rgb_writer is not None and self._rgb_handle is not None
        self._rgb_writer.writerow([seq, int(frame.host_ns), int(frame.dev_ts_us), rel_path])
        self._rgb_handle.flush()
        if robot_state is not None:
            self.append_robot_samples([robot_state])
        if self._preview_writer is not None:
            self._preview_writer.write(frame.bgr)
        self._recorded_frames += 1
        return seq

    def append_robot_samples(self, samples: Sequence["RobotState"]) -> int:
        """追加机械臂只读样本（按 host_ns 严格递增去重），返回新增条数。"""
        if not self._opened:
            self.open()
        added = 0
        for state in samples:
            if state is None or int(state.host_ns) <= self._last_robot_ns:
                continue
            joints = list(state.joints_deg)
            if len(joints) != 6:
                raise ValueError(f"joints_deg 必须 6 维，收到 {len(joints)}")
            assert self._joint_writer is not None and self._pose_writer is not None
            gripper = "" if state.gripper_mm is None else f"{float(state.gripper_mm):.4f}"
            self._joint_writer.writerow(
                [self._robot_seq, int(state.host_ns)] + [f"{float(v):.6f}" for v in joints] + [gripper]
            )
            self._pose_writer.writerow([
                self._robot_seq, int(state.host_ns),
                f"{float(state.x_mm):.4f}", f"{float(state.y_mm):.4f}", f"{float(state.z_mm):.4f}",
                f"{float(state.rx_deg):.6f}", f"{float(state.ry_deg):.6f}", f"{float(state.rz_deg):.6f}",
                int(state.ctrl_mode), int(state.arm_status), int(state.motion_status),
            ])
            self._last_robot_ns = int(state.host_ns)
            self._robot_seq += 1
            added += 1
        if added:
            self.flush()
        return added

    # ------------------------------------------------------------------
    # 关键帧
    # ------------------------------------------------------------------
    def allocate_seq(self) -> int:
        """为“非录制帧”的手动关键帧分配唯一序号。"""
        seq = self._seq
        self._seq += 1
        return seq

    def save_keyframe(self, frame: "CameraFrame", robot_state: "RobotState", corners: np.ndarray,
                      quality: dict, sync_dt_ms: float, seq: int | None = None) -> dict:
        """保存一帧关键帧（图像 + 角点 JSON + samples.json 条目），返回样本字典。"""
        if not self._opened:
            self.open()
        if seq is None:
            seq = self.allocate_seq()
        corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        if corners.shape[0] != self.cols * self.rows:
            raise ValueError(f"角点数应为 {self.cols * self.rows}，收到 {corners.shape[0]}")
        image_rel = f"keyframes/images/{seq:06d}.jpg"
        corners_rel = f"keyframes/corners/{seq:06d}.json"
        ok = cv2.imwrite(str(self.session_dir / image_rel), frame.bgr,
                         [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            raise RuntimeError(f"写入关键帧图像失败: {image_rel}")
        grid = [[c, r] for r in range(self.rows) for c in range(self.cols)]
        corners_doc = {
            "image": f"{seq:06d}.jpg",
            "corners": [[round(float(u), 4), round(float(v), 4)] for u, v in corners],
            "grid": grid,
        }
        self._atomic_write_json(self.session_dir / corners_rel, corners_doc)
        sample = {
            "seq": int(seq),
            "host_ns": int(frame.host_ns),
            "image": image_rel,
            "corners_file": corners_rel,
            "robot": {
                "joints_deg": [float(v) for v in robot_state.joints_deg],
                "end_pose": {
                    "x_mm": float(robot_state.x_mm),
                    "y_mm": float(robot_state.y_mm),
                    "z_mm": float(robot_state.z_mm),
                    "rx_deg": float(robot_state.rx_deg),
                    "ry_deg": float(robot_state.ry_deg),
                    "rz_deg": float(robot_state.rz_deg),
                },
                "host_ns": int(robot_state.host_ns),
            },
            "quality": quality,
            "sync_dt_ms": round(float(sync_dt_ms), 4),
        }
        self._samples = [s for s in self._samples if s["seq"] != sample["seq"]]
        self._samples.append(sample)
        self._kf_count = len(self._samples)
        self.write_samples()
        return sample

    def reload_samples(self) -> int:
        """从磁盘重新加载 keyframes/samples.json（外部筛选后刷新计数）。"""
        path = self.kf_dir / "samples.json"
        if path.exists():
            try:
                with open(path, encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, list):
                    self._samples = loaded
                    self._kf_count = len(loaded)
            except (OSError, ValueError):
                pass
        return self._kf_count

    def write_samples(self) -> None:
        """原子写 keyframes/samples.json（按 seq 升序）。"""
        self._samples.sort(key=lambda item: item["seq"])
        self._atomic_write_json(self.kf_dir / "samples.json", self._samples)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _open_preview(self) -> None:
        if self._preview_writer is not None:
            return
        width = self._intrinsics["width"] if self._intrinsics else 640
        height = self._intrinsics["height"] if self._intrinsics else 480
        path = self.raw_dir / "preview.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                max(1.0, self.preview_fps), (int(width), int(height)))
        if not writer.isOpened():
            print(f"[recorder] 警告: 预览视频无法打开，禁用 preview.mp4 ({path})")
            writer.release()
            self._preview_writer = None
            return
        self._preview_writer = writer
        self._preview_size = (int(width), int(height))

    def _release_preview(self) -> None:
        if self._preview_writer is not None:
            try:
                self._preview_writer.release()
            finally:
                self._preview_writer = None

    @staticmethod
    def _atomic_write_json(path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    # ------------------------------------------------------------------
    # 只读属性
    # ------------------------------------------------------------------
    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def recorded_frames(self) -> int:
        return self._recorded_frames

    @property
    def keyframes_saved(self) -> int:
        return self._kf_count

    @property
    def intrinsics(self) -> dict | None:
        return self._intrinsics
