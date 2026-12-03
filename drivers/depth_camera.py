#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Orbbec RGB-D 相机驱动（DaBai DC1 / OrbbecSDK v1.10.37 C++ 桥接的 Python 封装）。

桥接进程：``native/build/orbbec_depth_bridge``（见 ``native/build_depth.sh``），
同时输出 **彩色 JPEG** 与 **已对齐到彩色的深度 Z16**，因此 ``(u, v)`` 像素的
``depth_mm`` 与 ``bgr`` 一一对应（深度已重投影到彩色像素坐标）。

协议（详见 docs/RGBD_VISION.md，与彩色桥接 ``orbbec_bridge`` 的 OBF1 不同）：
1. 启动成功先写一行 JSON（``\\n`` 结尾），含 color/depth 内参、畸变、对齐标志、
   ``depth_value_scale``（depth_mm = raw_u16 * scale，实测 = 1.0）。
2. 之后连续写小端记录（帧头 48 字节，对应 struct ``"<4sQQQIIIIf"``）：
   magic ``b"OBF2"``, host_ns:u64, depth_ts_us:u64, color_ts_us:u64,
   width:u32, height:u32, color_size:u32, depth_size:u32, depth_value_scale:f32，
   紧跟 ``color_size`` 字节 JPEG，再紧跟 ``depth_size`` 字节小端 uint16 深度原始值。

用法::

    from drivers.depth_camera import DepthCamera

    cam = DepthCamera(width=640, height=480, fps=30)   # 构造不取流
    cam.start()                                       # 起桥接 + 读内参，失败抛 RuntimeError
    bgr, depth_mm, host_ns = cam.read(timeout=1.0)    # depth_mm: H×W float32，单位毫米
    cam.stop()                                        # 幂等

    python3 -m drivers.depth_camera --check           # 自检：存一帧彩色+深度可视化+打印统计

时间基准：``host_ns`` 是桥接收到该帧时的 ``time.monotonic_ns()``，与 ``PiperRobot``
样本的 ``host_ns`` 同源，**这是相机与机械臂对齐的唯一时间基准**；设备时间戳仅留档。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import select
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from drivers.orbbec_camera import CameraIntrinsics

_LOG = logging.getLogger(__name__)

# 帧记录头（小端 48 字节）：magic, host_ns, depth_ts_us, color_ts_us, w, h, color_size,
# depth_size, depth_value_scale
_HEADER = struct.Struct("<4sQQQIIIIf")
_MAGIC = b"OBF2"
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SDK_DIR = "/home/mio/orbbec_v1/sdk/OrbbecSDK_v1.10.37"


@dataclass
class DepthFrame:
    """一帧 RGB-D。``depth_mm`` 已乘过 depth_value_scale，单位毫米，无效像素为 0。"""

    bgr: np.ndarray          # H×W×3 uint8 BGR（彩色）
    depth_mm: np.ndarray     # H×W float32 深度（毫米，已对齐到彩色像素）
    host_ns: int             # 桥接收到帧时刻的 monotonic ns（与机械臂对齐的唯一基准）
    color_ts_us: int         # 彩色设备时间戳（微秒，仅留档）
    depth_ts_us: int         # 深度设备时间戳（微秒，仅留档）
    width: int
    height: int
    seq: int
    depth_scale: float       # depth_mm = raw_u16 * depth_scale
    aligned: bool            # 深度是否与彩色像素一一对应


class DepthCamera:
    """Orbbec 彩色+深度相机（深度已对齐到彩色）。构造只校验参数，start() 才拉流。"""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        *,
        quality: int = 95,
        align: str = "sw",
        bridge_path: str | os.PathLike[str] | None = None,
        serial: str | None = None,
        sdk_dir: str | os.PathLike[str] | None = None,
        start_timeout: float = 25.0,
    ) -> None:
        for name, value in (("width", width), ("height", height), ("fps", fps)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} 必须是 int，收到 {type(value).__name__}")
        if not (16 <= width <= 8192) or not (16 <= height <= 8192):
            raise ValueError(f"分辨率越界: {width}x{height}")
        if not 1 <= fps <= 240:
            raise ValueError(f"fps 越界(1..240): {fps}")
        if not 1 <= quality <= 100:
            raise ValueError(f"JPEG quality 越界(1..100): {quality}")
        if align not in ("sw", "none"):
            raise ValueError(f"align 只支持 sw/none: {align}")
        self.width, self.height, self.fps, self.quality, self.align = width, height, fps, quality, align
        self._sdk_dir = Path(sdk_dir) if sdk_dir else Path(
            os.environ.get("ORBBEC_SDK_DIR", DEFAULT_SDK_DIR))
        self.serial = (serial or os.environ.get("ORBBEC_SERIAL") or "").strip()
        if bridge_path is not None:
            self._bridge_path = Path(bridge_path)
        elif os.environ.get("ORBBEC_DEPTH_BRIDGE"):
            self._bridge_path = Path(os.environ["ORBBEC_DEPTH_BRIDGE"])
        else:
            self._bridge_path = _PROJECT_ROOT / "native" / "build" / "orbbec_depth_bridge"
        self._start_timeout = float(start_timeout)
        self._proc: Optional["subprocess.Popen[bytes]"] = None
        self._info: dict[str, Any] = {}
        self._color_intr: Optional[CameraIntrinsics] = None
        self._depth_intr: Optional[CameraIntrinsics] = None
        self._aligned = False
        self._depth_scale = 1.0
        self._seq = 0
        self._buf = bytearray()
        self._eof = False
        self._stderr_lines: list[str] = []
        self._stderr_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 只读属性
    @property
    def intrinsics(self) -> CameraIntrinsics:
        """彩色内参；因深度已对齐到彩色，RGB-D 像素反投影统一用这一套。"""
        if self._color_intr is None:
            raise RuntimeError("相机尚未启动（请先调用 start()）")
        return self._color_intr

    @property
    def depth_intrinsics(self) -> CameraIntrinsics:
        """深度相机**原生**内参（对齐前的 640x400 深度系，仅诊断/留档用）。"""
        if self._depth_intr is None:
            raise RuntimeError("相机尚未启动（请先调用 start()）")
        return self._depth_intr

    @property
    def aligned(self) -> bool:
        """深度是否已对齐到彩色像素（True 才可把 depth_mm 与 bgr 逐像素对应）。"""
        return self._aligned

    @property
    def depth_scale(self) -> float:
        return self._depth_scale

    @property
    def device_info(self) -> dict[str, Any]:
        return dict(self._info.get("device") or {})

    @property
    def info(self) -> dict[str, Any]:
        """桥接启动 JSON 原样（排查用）。"""
        return dict(self._info)

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> CameraIntrinsics:
        """启动桥接并读取内参；失败抛 RuntimeError。重复调用安全。"""
        with self._lock:
            if self.is_running and self._color_intr is not None:
                return self._color_intr
            self._close_locked()
            if not self._bridge_path.is_file():
                raise RuntimeError(
                    f"找不到深度桥接可执行文件: {self._bridge_path}；请先执行 bash native/build_depth.sh")
            cmd = [str(self._bridge_path), "--width", str(self.width), "--height", str(self.height),
                   "--fps", str(self.fps), "--quality", str(self.quality), "--align", self.align]
            if self.serial:
                cmd += ["--serial", self.serial]
            env = os.environ.copy()
            sdk_lib = self._sdk_dir / "SDK" / "lib"
            old = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{sdk_lib}:{old}" if old else str(sdk_lib)
            _LOG.debug("启动深度桥接: %s", " ".join(cmd))
            try:
                self._proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, env=env)
            except OSError as exc:
                raise RuntimeError(f"启动深度桥接失败: {exc}") from exc
            self._buf.clear()
            self._eof, self._stderr_lines = False, []
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr, args=(self._proc.stderr,), daemon=True,
                name="orbbec-depth-bridge-stderr")
            self._stderr_thread.start()
            info = self._read_startup_json(timeout=self._start_timeout)
            if not info.get("ok", False):
                err = info.get("error", "未知错误")
                tail = " | ".join(self._stderr_lines[-6:])
                self._close_locked()
                raise RuntimeError(f"深度桥接启动失败: {err}" + (f"（stderr: {tail}）" if tail else ""))
            self._info = dict(info)
            self._aligned = bool(info.get("aligned", False))
            self._depth_scale = float(info.get("depth_value_scale", 1.0))
            self._color_intr = CameraIntrinsics.from_bridge(
                {"intrinsics": info.get("color_intrinsics", {}),
                 "distortion": info.get("color_distortion", {})})
            self._depth_intr = CameraIntrinsics.from_bridge(
                {"intrinsics": info.get("depth_intrinsics", {}),
                 "distortion": info.get("depth_distortion", {})})
            self._seq = 0
            intr = self._color_intr
            _LOG.info("RGB-D 相机已启动: %dx%d@%s fps | 对齐=%s scale=%.6g | "
                      "color fx=%.3f fy=%.3f cx=%.3f cy=%.3f | depth(原生) %dx%d",
                      info.get("width"), info.get("height"), info.get("fps", self.fps),
                      self._aligned, self._depth_scale, intr.fx, intr.fy, intr.cx, intr.cy,
                      self._depth_intr.width, self._depth_intr.height)
            note = info.get("resolution_note")
            if note:
                _LOG.warning("分辨率/帧率偏差: %s", note)
            if self.align != "none" and not self._aligned:
                _LOG.warning("桥接报告深度未对齐到彩色，deps 与 bgr 不能逐像素对应！")
            return intr

    def read_frame(self, timeout: float = 1.0) -> Optional[DepthFrame]:
        """读一帧完整 RGB-D：超时返回 None；桥接退出/EOF 抛 RuntimeError。"""
        if self._proc is None or self._color_intr is None:
            raise RuntimeError("相机尚未启动（请先调用 start()）")
        deadline = time.monotonic() + max(0.0, float(timeout))
        header = self._read_exact(_HEADER.size, deadline)
        if header is None:
            if self._eof:
                raise RuntimeError(self._exit_reason())
            return None
        magic, host_ns, depth_ts, color_ts, width, height, color_size, depth_size, scale = \
            _HEADER.unpack(header)
        if magic != _MAGIC:
            raise RuntimeError(f"深度桥接协议错乱: magic={magic!r}（期望 {_MAGIC!r}）")
        payload = self._read_exact(color_size + depth_size, deadline + 2.0)
        if payload is None:
            self._eof = True
            raise RuntimeError("读取帧负载超时/桥接已退出，字节流已失步")
        bgr = cv2.imdecode(np.frombuffer(payload[:color_size], dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"彩色 JPEG 解码失败（{color_size} 字节）")
        depth_raw = np.frombuffer(payload[color_size:], dtype="<u2")
        expected = width * height
        if depth_raw.size != expected:
            raise RuntimeError(f"深度负载尺寸异常: {depth_raw.size} != {expected}（{width}x{height}）")
        depth_mm = depth_raw.reshape(height, width).astype(np.float32) * float(scale)
        frame = DepthFrame(bgr=bgr, depth_mm=depth_mm, host_ns=int(host_ns),
                           color_ts_us=int(color_ts), depth_ts_us=int(depth_ts),
                           width=int(width), height=int(height), seq=self._seq,
                           depth_scale=float(scale), aligned=self._aligned)
        self._seq += 1
        return frame

    def read(self, timeout: float = 1.0) -> tuple[np.ndarray, np.ndarray, int]:
        """契约接口：返回 ``(bgr, depth_mm, host_ns)``；超时抛 RuntimeError。

        需要设备时间戳等完整信息时用 :meth:`read_frame`。
        """
        frame = self.read_frame(timeout=timeout)
        if frame is None:
            raise RuntimeError(f"读帧超时（{timeout}s）")
        return frame.bgr, frame.depth_mm, frame.host_ns

    def stop(self) -> None:
        """关闭桥接进程；幂等、不抛异常。"""
        with self._lock:
            self._close_locked()

    def __enter__(self) -> "DepthCamera":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------ 内部实现
    def _read_startup_json(self, timeout: float) -> dict[str, Any]:
        """读启动 JSON 行；跳过任何非 JSON 噪声（防御性）。"""
        deadline = time.monotonic() + timeout
        while True:
            line = self._read_line(deadline)
            if line is None:
                tail = " | ".join(self._stderr_lines[-6:])
                raise RuntimeError("等待深度桥接启动 JSON 超时" + (f"（stderr: {tail}）" if tail else ""))
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                return dict(json.loads(text))
            except json.JSONDecodeError:
                _LOG.debug("忽略桥接非 JSON 输出: %s", text)

    def _drain_stderr(self, stream: Any) -> None:
        """后台消费桥接 stderr，避免管道写满阻塞子进程。"""
        try:
            for raw in iter(stream.readline, b""):
                text = raw.decode("utf-8", errors="replace").rstrip()
                if not text:
                    continue
                self._stderr_lines.append(text)
                if len(self._stderr_lines) > 200:
                    del self._stderr_lines[:100]
                _LOG.debug("[depth-bridge] %s", text)
        except (ValueError, OSError):
            pass

    def _read_line(self, deadline: float) -> Optional[bytes]:
        while True:
            idx = self._buf.find(b"\n")
            if idx >= 0:
                line = bytes(self._buf[:idx])
                del self._buf[: idx + 1]
                return line
            if not self._fill(deadline):
                return None

    def _read_exact(self, size: int, deadline: float) -> Optional[bytes]:
        while len(self._buf) < size:
            if not self._fill(deadline):
                return None
        data = bytes(self._buf[:size])
        del self._buf[:size]
        return data

    def _fill(self, deadline: float) -> bool:
        """从 stdout 管道补数据到缓冲区；成功 True，超时/EOF False。"""
        if self._eof or self._proc is None or self._proc.stdout is None:
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            ready, _, _ = select.select([self._proc.stdout], [], [], remaining)
        except (OSError, ValueError):
            self._eof = True
            return False
        if not ready:
            return False
        try:
            chunk = os.read(self._proc.stdout.fileno(), 1 << 20)
        except OSError:
            chunk = b""
        if not chunk:
            self._eof = True
            return False
        self._buf.extend(chunk)
        return True

    def _exit_reason(self) -> str:
        code = self._proc.poll() if self._proc is not None else None
        tail = " | ".join(self._stderr_lines[-8:])
        return f"深度桥接进程已退出（exit_code={code}）" + (f"；stderr: {tail}" if tail else "")

    def _close_locked(self) -> None:
        proc, self._proc = self._proc, None
        self._color_intr = None
        self._depth_intr = None
        self._info = {}
        self._aligned = False
        self._eof = True
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()           # SIGTERM -> 桥接优雅退出
                    # 桥接可能正阻塞在 fwrite（管道满）：先关读端让写端拿到 EPIPE
                    with contextlib.suppress(OSError):
                        proc.stdout and proc.stdout.close()
                    proc.wait(timeout=3.0)
                except (subprocess.TimeoutExpired, OSError):
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
            for stream in (proc.stdout, proc.stderr):
                with contextlib.suppress(OSError):
                    stream and stream.close()
        thread, self._stderr_thread = self._stderr_thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._buf.clear()


# ---------------------------------------------------------------------- CLI 自检
def _depth_vis(depth_mm: np.ndarray, max_mm: float = 2000.0) -> np.ndarray:
    """深度图伪彩色（无效像素=黑）。"""
    valid = depth_mm > 0
    norm = np.zeros_like(depth_mm, dtype=np.float32)
    if valid.any():
        norm[valid] = np.clip(depth_mm[valid] / max_mm, 0.0, 1.0)
    vis = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    vis[~valid] = (0, 0, 0)
    return vis


def _check(args: argparse.Namespace) -> int:
    """--check：抓 5 帧，打印内参与深度统计，存彩色/深度可视化。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = DepthCamera(width=args.width, height=args.height, fps=args.fps,
                      bridge_path=args.bridge, align=args.align, serial=getattr(args, 'serial', None))
    try:
        intr = cam.start()
        print("=== 彩色内参（深度已对齐到此像素坐标） ===")
        print(json.dumps(intr.to_dict(), ensure_ascii=False, indent=2))
        print("=== 深度原生内参 ===")
        print(json.dumps(cam.depth_intrinsics.to_dict(), ensure_ascii=False, indent=2))
        print(f"设备: {cam.device_info} | aligned={cam.aligned} depth_scale={cam.depth_scale}")
        frames: list[DepthFrame] = []
        for _ in range(5):
            frame = cam.read_frame(timeout=3.0)
            if frame is None:
                print("!! 读帧超时（3s）")
                return 1
            frames.append(frame)
    finally:
        cam.stop()
    first = frames[0]
    cv2.imwrite(str(out_dir / "color.jpg"), first.bgr)
    cv2.imwrite(str(out_dir / "depth_vis.png"), _depth_vis(first.depth_mm))
    np.save(str(out_dir / "depth_mm.npy"), first.depth_mm)
    for f in frames:
        valid = f.depth_mm > 0
        ratio = 100.0 * valid.sum() / valid.size
        zs = f.depth_mm[valid]
        print(f"seq={f.seq} host_ns={f.host_ns} {f.width}x{f.height} 有效深度={ratio:.1f}% "
              f"min={zs.min():.0f} p50={np.percentile(zs, 50):.0f} max={zs.max():.0f} mm")
    dt = (frames[-1].host_ns - frames[0].host_ns) * 1e-9
    fps = (len(frames) - 1) / dt if dt > 0 else 0.0
    print(f"帧率（host_ns 统计）: {fps:.2f} fps")
    print(f"输出: {out_dir}/color.jpg, {out_dir}/depth_vis.png, {out_dir}/depth_mm.npy")
    if not first.aligned:
        print("!! 深度未对齐到彩色，不能用于 RGB-D 定位")
        return 1
    if 100.0 * (first.depth_mm > 0).sum() / first.depth_mm.size < 5.0:
        print("!! 有效深度像素不足 5%")
        return 1
    print("=== --check 通过 ===")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Orbbec RGB-D 相机自检（DaBai DC1，深度已对齐彩色）")
    parser.add_argument("--check", action="store_true", help="运行端到端自检")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--align", default="sw", choices=["sw", "none"])
    parser.add_argument("--bridge", default=None, help="桥接路径（默认 native/build/orbbec_depth_bridge）")
    parser.add_argument("--serial", default=None, help="按序列号选相机（多相机时）")
    parser.add_argument("--save-dir", default=str(_PROJECT_ROOT / "debug" / "depth_check"),
                        help="自检图片保存目录")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.check:
        _build_parser().print_help()
        return 2
    return _check(args)


if __name__ == "__main__":
    raise SystemExit(main())
