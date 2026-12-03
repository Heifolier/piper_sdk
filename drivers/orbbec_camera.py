"""Orbbec 相机驱动（DaBai DC1 / OrbbecSDK v1.10.37 C++ 桥接的 Python 封装）。

- OrbbecSDK v1 无 Python 绑定：取图与内参都来自子进程 ``native/orbbec_bridge``；
- 子进程 stdout 传内参 JSON + 二进制帧记录，stderr 只放日志；
- ``host_ns`` 是桥接收到帧时的 ``CLOCK_MONOTONIC``，与 Python ``time.monotonic_ns()`` 同源，
  **这是与机械臂数据对齐的唯一时间基准**；``dev_ts_us`` 仅留档。

用法：``cam = OrbbecCamera(640, 480, 30); cam.start(); cam.read(1.0); cam.stop()``；
自检：``python3 -m drivers.orbbec_camera --check``。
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
from typing import Any

import cv2
import numpy as np

_LOG = logging.getLogger(__name__)

# 帧记录头（小端 32 字节）：magic "OBF1", host_ns:u64, dev_ts_us:u64, width:u32, height:u32, size:u32
_HEADER = struct.Struct("<4sQQIII")
_MAGIC = b"OBF1"
DEFAULT_SDK_DIR = "/home/mio/orbbec_v1/sdk/OrbbecSDK_v1.10.37"
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CameraIntrinsics:
    """相机内参；字段名严格按 docs/CONTRACT.md。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str = "None"  # 原样保留 SDK 名称，如 "Brown Conrady"/"None"
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)  # 桥接上报的 SDK 原始字段，便于排查

    def to_dict(self) -> dict[str, Any]:
        """转成写 metadata / camera_intrinsics.yaml 用的扁平字典。"""
        keys = ("width", "height", "fx", "fy", "cx", "cy", "distortion_model",
                "k1", "k2", "p1", "p2", "k3")
        return {k: getattr(self, k) for k in keys}

    @classmethod
    def from_bridge(cls, info: dict[str, Any]) -> CameraIntrinsics:
        """从桥接启动 JSON 构造；结构不符时抛 RuntimeError。"""
        try:
            i, d = info["intrinsics"], info.get("distortion") or {}
            return cls(
                width=int(i["width"]), height=int(i["height"]), fx=float(i["fx"]),
                fy=float(i["fy"]), cx=float(i["cx"]), cy=float(i["cy"]),
                distortion_model=str(d.get("model", "None")), k1=float(d.get("k1", 0.0)),
                k2=float(d.get("k2", 0.0)), p1=float(d.get("p1", 0.0)),
                p2=float(d.get("p2", 0.0)), k3=float(d.get("k3", 0.0)), raw=dict(info))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"桥接内参 JSON 结构异常: {exc}; 原始数据={info!r}") from exc


@dataclass
class CameraFrame:
    """一帧彩色图。bgr: H×W×3 uint8 BGR，可直接喂 OpenCV。"""

    bgr: np.ndarray
    host_ns: int  # 桥接收到帧时刻的 monotonic ns，与机械臂对齐的唯一基准
    dev_ts_us: int  # 设备时间戳（微秒），仅留档
    width: int
    height: int
    seq: int


class OrbbecCamera:
    """Orbbec Color 相机。构造只校验参数，start() 才真正拉流。"""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        *,
        quality: int = 95,
        bridge_path: str | os.PathLike[str] | None = None,
        serial: str | None = None,
        sdk_dir: str | os.PathLike[str] | None = None,
        start_timeout: float = 20.0,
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
        self.width, self.height, self.fps, self.quality = width, height, fps, quality
        self._sdk_dir = Path(sdk_dir) if sdk_dir else Path(
            os.environ.get("ORBBEC_SDK_DIR", DEFAULT_SDK_DIR))
        self.serial = (serial or os.environ.get("ORBBEC_SERIAL") or "").strip()
        if bridge_path is not None:
            self._bridge_path = Path(bridge_path)
        elif os.environ.get("ORBBEC_BRIDGE"):
            self._bridge_path = Path(os.environ["ORBBEC_BRIDGE"])
        else:
            self._bridge_path = _PROJECT_ROOT / "native" / "build" / "orbbec_bridge"
        self._start_timeout = float(start_timeout)
        self._proc: subprocess.Popen[bytes] | None = None
        self._intrinsics: CameraIntrinsics | None = None
        self._format = "jpeg"
        self._seq = 0
        self._buf = bytearray()
        self._eof = False
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 只读属性
    @property
    def intrinsics(self) -> CameraIntrinsics:
        if self._intrinsics is None:
            raise RuntimeError("相机尚未启动（请先调用 start()）")
        return self._intrinsics

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def source_format(self) -> str:
        """SDK 实际输出的原始像素格式（RGB/MJPG/YUYV 等），排查用。"""
        return str(self.intrinsics.raw.get("source_format", "unknown"))

    @property
    def resolution_note(self) -> str:
        """请求分辨率/帧率不被支持时，桥接在此说明自动选择的结果。"""
        return str(self.intrinsics.raw.get("resolution_note") or "")

    @property
    def device_info(self) -> dict[str, Any]:
        """设备名/序列号/固件（采集端写 metadata 用）。"""
        return dict(self.intrinsics.raw.get("device") or {})

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> CameraIntrinsics:
        """启动桥接并读取内参；失败抛 RuntimeError。重复调用安全。"""
        with self._lock:
            if self.is_running and self._intrinsics is not None:
                return self._intrinsics
            self._close_locked()
            if not self._bridge_path.is_file():
                raise RuntimeError(
                    f"找不到桥接可执行文件: {self._bridge_path}；请先执行 bash native/build.sh")
            cmd = [str(self._bridge_path), "--width", str(self.width), "--height",
                   str(self.height), "--fps", str(self.fps), "--format", "jpeg",
                   "--quality", str(self.quality)]
            if self.serial:
                cmd += ["--serial", self.serial]
            env = os.environ.copy()
            sdk_lib = self._sdk_dir / "SDK" / "lib"
            old = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{sdk_lib}:{old}" if old else str(sdk_lib)
            _LOG.debug("启动桥接: %s", " ".join(cmd))
            try:
                self._proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, env=env)
            except OSError as exc:
                raise RuntimeError(f"启动桥接失败: {exc}") from exc
            self._buf.clear()
            self._eof, self._stderr_lines = False, []
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr, args=(self._proc.stderr,), daemon=True,
                name="orbbec-bridge-stderr")
            self._stderr_thread.start()
            info = self._read_startup_json(timeout=self._start_timeout)
            if not info.get("ok", False):
                err = info.get("error", "未知错误")
                tail = " | ".join(self._stderr_lines[-6:])
                self._close_locked()
                raise RuntimeError(f"桥接启动失败: {err}" + (f"（stderr: {tail}）" if tail else ""))
            self._intrinsics = CameraIntrinsics.from_bridge(info)
            self._format = str(info.get("format", "jpeg"))
            self._seq = 0
            intr = self._intrinsics
            _LOG.info("相机已启动: %dx%d@%s fps（源格式 %s）fx=%.3f fy=%.3f cx=%.3f cy=%.3f 畸变=%s",
                      intr.width, intr.height, info.get("fps", self.fps), self.source_format,
                      intr.fx, intr.fy, intr.cx, intr.cy, intr.distortion_model)
            if self.resolution_note:
                _LOG.warning("分辨率/帧率偏差: %s", self.resolution_note)
            return intr

    def read(self, timeout: float = 1.0) -> CameraFrame | None:
        """读一帧：超时返回 None；桥接退出/EOF 抛 RuntimeError。内部不做耗时处理。"""
        if self._proc is None or self._intrinsics is None:
            raise RuntimeError("相机尚未启动（请先调用 start()）")
        deadline = time.monotonic() + max(0.0, float(timeout))
        header = self._read_exact(_HEADER.size, deadline)
        if header is None:
            if self._eof:
                raise RuntimeError(self._exit_reason())
            return None
        magic, host_ns, dev_ts_us, width, height, size = _HEADER.unpack(header)
        if magic != _MAGIC:
            raise RuntimeError(f"桥接协议错乱: magic={magic!r}（期望 {_MAGIC!r}）")
        # 头部已消费，payload 必须读完，否则字节流无法重新同步
        payload = self._read_exact(size, deadline + 2.0)
        if payload is None:
            self._eof = True
            raise RuntimeError("读取帧负载超时/桥接已退出，字节流已失步")
        if self._format == "jpeg":
            bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"JPEG 解码失败（{size} 字节）")
        else:  # raw BGR
            bgr = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).copy()
        frame = CameraFrame(bgr=bgr, host_ns=int(host_ns), dev_ts_us=int(dev_ts_us),
                            width=int(width), height=int(height), seq=self._seq)
        self._seq += 1
        return frame

    def stop(self) -> None:
        """关闭桥接进程；幂等、不抛异常。"""
        with self._lock:
            self._close_locked()

    # ------------------------------------------------------------------ 内部实现
    def _read_startup_json(self, timeout: float) -> dict[str, Any]:
        """读启动 JSON 行；跳过任何非 JSON 噪声（防御性）。"""
        deadline = time.monotonic() + timeout
        while True:
            line = self._read_line(deadline)
            if line is None:
                tail = " | ".join(self._stderr_lines[-6:])
                raise RuntimeError("等待桥接启动 JSON 超时" + (f"（stderr: {tail}）" if tail else ""))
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
                _LOG.debug("[bridge] %s", text)
        except (ValueError, OSError):
            pass

    def _read_line(self, deadline: float) -> bytes | None:
        while True:
            idx = self._buf.find(b"\n")
            if idx >= 0:
                line = bytes(self._buf[:idx])
                del self._buf[: idx + 1]
                return line
            if not self._fill(deadline):
                return None

    def _read_exact(self, size: int, deadline: float) -> bytes | None:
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
        return f"桥接进程已退出（exit_code={code}）" + (f"；stderr: {tail}" if tail else "")

    def _close_locked(self) -> None:
        proc, self._proc = self._proc, None
        self._intrinsics = None
        self._eof = True
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()  # SIGTERM -> 桥接优雅退出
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
def _check(args: argparse.Namespace) -> int:
    """--check：打印内参、抓 5 帧并保存 debug/cam_check.jpg（契约要求的最小自检）。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = OrbbecCamera(width=args.width, height=args.height, fps=args.fps,
                       bridge_path=args.bridge, serial=args.serial)
    try:
        intr = cam.start()
        print("=== 内参（实测） ===")
        print(json.dumps(intr.to_dict(), ensure_ascii=False, indent=2))
        print(f"设备: {cam.device_info}  源格式: {cam.source_format}  "
              f"分辨率/帧率偏差: {cam.resolution_note or '无'}")
        frames: list[CameraFrame] = []
        for _ in range(5):
            frame = cam.read(timeout=2.0)
            if frame is None:
                print("!! 读帧超时（2s）")
                return 1
            frames.append(frame)
            cv2.imwrite(str(out_dir / f"frame_{len(frames) - 1:03d}.jpg"), frame.bgr)
    finally:
        cam.stop()
    cv2.imwrite(str(out_dir.parent / "cam_check.jpg"), frames[0].bgr)
    for f in frames:
        print(f"seq={f.seq} host_ns={f.host_ns} dev_ts_us={f.dev_ts_us} {f.width}x{f.height} "
              f"mean={f.bgr.mean():.2f} std={f.bgr.std():.2f} BGR均值={f.bgr.reshape(-1, 3).mean(axis=0).round(2).tolist()}")
    print(f"图像已保存: {out_dir}/frame_000..004.jpg 与 {out_dir.parent}/cam_check.jpg")
    if frames[0].bgr.mean() < 1.0 or frames[0].bgr.std() < 1.0:
        print("!! 图像疑似全黑/无内容")
        return 1
    print("=== --check 通过 ===")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Orbbec 相机驱动自检（DaBai DC1）")
    parser.add_argument("--check", action="store_true", help="运行端到端自检")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--bridge", default=None, help="桥接路径（默认 native/build/orbbec_bridge）")
    parser.add_argument("--serial", default=None, help="按序列号选相机（多相机时）")
    parser.add_argument("--save-dir", default=str(_PROJECT_ROOT / "debug" / "cam_check"),
                        help="自检图片保存目录")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.check:
        _build_parser().print_help()
        return 2
    return _check(args)


if __name__ == "__main__":
    raise SystemExit(main())
