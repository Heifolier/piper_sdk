#!/usr/bin/env python3
"""PiPER 手眼标定采集 CLI（CONTRACT 第 4 节）。

用法示例：
    DISPLAY=:1 python3 scripts/collect.py --session data/sessions/session_x
    python3 scripts/collect.py                      # 自动生成 data/sessions/session_YYYYmmdd_HHMMSS
    python3 scripts/collect.py --fake --duration 6  # 无硬件自测（假相机 + 假机械臂）
    python3 scripts/collect.py --headless --fake --duration 5 --auto-record  # 纯数据链路测试

按键：r 录制开关 / s 或空格 手动保存关键帧 / k 立即筛选 / q 或 ESC 退出。
安全约束：全程只读机械臂状态，绝不发送任何运动指令。
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acquisition import fakes  # noqa: E402
from acquisition.keyframe_selector import load_config, select_from_session  # noqa: E402
from acquisition.quality import (  # noqa: E402
    combine_total,
    detect_corners,
    sharpness,
    static_quality,
)
from acquisition.recorder import Recorder  # noqa: E402
from acquisition.synchronizer import Synchronizer  # noqa: E402
from ui.calibration_viewer import CalibrationViewer, OverlayStatus  # noqa: E402

_STOP = False


def _handle_signal(signum: int, _frame: object) -> None:
    """Ctrl-C / SIGTERM：只置标志，交给主循环 finally 安全收尾。"""
    global _STOP
    _STOP = True
    print(f"\n[collect] 收到信号 {signum}，安全退出中...")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="PiPER 手眼标定数据采集（OpenCV GUI）")
    parser.add_argument("--session", type=str, default=None,
                        help="输出 session 目录（默认 data/sessions/session_YYYYmmdd_HHMMSS）")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "collect.yaml"))
    parser.add_argument("--width", type=int, default=None, help="覆盖采集宽度")
    parser.add_argument("--height", type=int, default=None, help="覆盖采集高度")
    parser.add_argument("--fps", type=float, default=None, help="覆盖采集帧率")
    parser.add_argument("--no-preview", action="store_true", help="不写 raw/preview.mp4")
    parser.add_argument("--fake", action="store_true", help="使用假相机/假机械臂（无硬件自测）")
    parser.add_argument("--headless", action="store_true", help="不创建 OpenCV 窗口（自动化测试）")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="自动运行 N 秒后退出（0=一直运行）")
    parser.add_argument("--auto-record", action="store_true", help="启动后立即开始连续录制")
    parser.add_argument("--no-select", action="store_true", help="退出时不做自动关键帧筛选")
    parser.add_argument("--status-interval", type=float, default=0.0,
                        help="每隔 N 秒打印一行 HUD 状态（0=不打印，联调用）")
    parser.add_argument("--notes", type=str, default="", help="写入 metadata.json 的备注")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# 设备装配
# ---------------------------------------------------------------------------
def _fake_camera_images(width: int, height: int) -> list:  # noqa: ANN201 - 合成图像列表
    """生成 24 张不同位姿的合成棋盘图，供 --fake 端到端测试使用。"""
    intrinsics = fakes.make_intrinsics(width, height)
    images = []
    for index in range(24):
        import math

        angle = 2.0 * math.pi * index / 24.0
        rvec = (18.0 * math.sin(angle * 1.7), 14.0 * math.cos(angle * 1.3),
                20.0 * math.sin(angle * 0.9))
        center = (0.07 * math.sin(angle), 0.05 * math.cos(angle * 1.4),
                  0.62 + 0.10 * ((index % 4) / 3.0))
        tvec = fakes.pose_from_center(rvec, center)
        images.append(fakes.render_chessboard(intrinsics, rvec, tvec))
    return images


def _build_camera(args: argparse.Namespace, cfg: dict) -> object:  # noqa: ANN401
    """按配置构造相机驱动（真实或假）。"""
    cam_cfg = cfg.get("camera", {})
    width = int(args.width or cam_cfg.get("width", 640))
    height = int(args.height or cam_cfg.get("height", 480))
    fps = float(args.fps or cam_cfg.get("fps", 30))
    if args.fake:
        intrinsics = fakes.make_intrinsics(width, height)
        return fakes.FakeCamera(width, height, fps,
                                images=_fake_camera_images(width, height),
                                intrinsics=intrinsics), intrinsics
    from drivers.orbbec_camera import OrbbecCamera  # 延迟导入：驱动未就绪时提示更清晰

    # 契约要求 fps 为 int；CLI 允许带小数，这里取整
    # 多相机：按 configs 里 camera.serial（或环境变量 ORBBEC_SERIAL）选设备
    serial = (cam_cfg.get("serial") or os.environ.get("ORBBEC_SERIAL") or "").strip() or None
    return OrbbecCamera(width=width, height=height, fps=int(round(fps)), serial=serial), None


def _build_arm(args: argparse.Namespace, cfg: dict) -> object:  # noqa: ANN401
    """按配置构造机械臂驱动（真实或假，均只读）。"""
    robot_cfg = cfg.get("robot", {})
    if args.fake:
        return fakes.FakeArm(can=robot_cfg.get("can", "can0"),
                             poll_hz=float(robot_cfg.get("poll_hz", 200)))
    from drivers.piper_robot import PiperRobot

    return PiperRobot(can=robot_cfg.get("can", "can0"),
                      poll_hz=float(robot_cfg.get("poll_hz", 200)))


def _session_dir(args: argparse.Namespace) -> Path:
    """确定输出目录：--session 或自动生成时间戳目录。"""
    if args.session:
        session = Path(args.session)
        if not session.is_absolute():
            session = ROOT / session
        if (session / "raw" / "rgb_index.csv").exists():
            raise SystemExit(f"[collect] session 已存在且包含数据: {session}（请指定新目录）")
        return session
    base = ROOT / "data" / "sessions"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session = base / f"session_{stamp}"
    index = 1
    while session.exists():
        session = base / f"session_{stamp}_{index}"
        index += 1
    return session


def _manual_save(recorder: Recorder, frame, sync: Synchronizer, corners, corners_ok: bool,
                 cfg: dict, seq: int | None) -> str:
    """手动保存当前帧为关键帧（同时抓取同步的机械臂状态）；返回提示信息。"""
    kf = cfg["keyframes"]
    board = cfg["board"]
    required = int(board["cols"]) * int(board["rows"])
    if not corners_ok or corners is None or int(corners.shape[0]) < required:
        return "SAVE FAIL: corners < 70"
    sync_result = sync.sync(frame.host_ns)
    if sync_result.state is None or not sync_result.ok:
        return f"SAVE FAIL: sync {sync_result.dt_ms:.1f} ms"
    steady = sync.is_steady(
        frame.host_ns,
        window_s=float(kf["steady"]["window_s"]),
        joint_tol_deg=float(kf["steady"]["joint_tol_deg"]),
        pose_tol_mm=float(kf["steady"]["pose_tol_mm"]),
        pose_tol_deg=float(kf["steady"]["pose_tol_deg"]),
    )
    if not steady:
        return "SAVE FAIL: arm moving"
    lap_var = sharpness(frame.bgr, corners)
    if lap_var < float(kf["lap_var_min"]):
        return f"SAVE FAIL: blur lap={lap_var:.1f}"
    quality = static_quality(
        int(corners.shape[0]), lap_var, steady, sync_result.dt_ms,
        required=required, lap_var_min=float(kf["lap_var_min"]),
        sync_dt_ms_max=float(kf["sync_dt_ms_max"]),
    )
    quality["total"] = combine_total(quality, kf["weights"])
    sample = recorder.save_keyframe(frame, sync_result.state, corners, quality,
                                    sync_result.dt_ms, seq=seq)
    return f"SAVED seq={sample['seq']}"


def _run_selection(session: Path, cfg: dict, recorder: Recorder | None,
                   corner_cache: dict | None) -> str:
    """跑一次自动关键帧筛选（失败不影响采集数据）。"""
    try:
        result = select_from_session(session, config=cfg, corner_cache=corner_cache,
                                     save=True, verbose=True)
        if recorder is not None:
            recorder.reload_samples()
        if not result.selected:
            return "SELECT: 0 keyframes"
        return f"SELECT: {len(result.selected)} keyframes"
    except Exception as exc:  # noqa: BLE001 - 筛选失败不应破坏已录数据
        return f"SELECT FAIL: {type(exc).__name__}"


# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------
def run(args: argparse.Namespace) -> int:
    """采集主流程。"""
    global _STOP
    _STOP = False
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    if not args.headless and not os.environ.get("DISPLAY"):
        os.environ["DISPLAY"] = ":1"  # 远程 ToDesk 桌面的会话
        print("[collect] 未显式指定 DISPLAY，默认使用 :1")

    cfg = load_config(args.config)
    board = cfg["board"]
    kf = cfg["keyframes"]
    board_size = (int(board["cols"]), int(board["rows"]))
    required = board_size[0] * board_size[1]
    session = _session_dir(args)
    rec_cfg = cfg.get("recording", {})
    preview = bool(rec_cfg.get("preview", True)) and not args.no_preview
    detect_every = max(1, int(rec_cfg.get("detect_every", 3)))

    camera, fake_intrinsics = _build_camera(args, cfg)
    arm = _build_arm(args, cfg)
    viewer = None if args.headless else CalibrationViewer(board_size=board_size).open()
    sync = Synchronizer(max_dt_ms=float(kf["sync_dt_ms_max"]))
    recorder = Recorder(
        session, board_cols=board_size[0], board_rows=board_size[1],
        square_m=float(board["square_m"]), preview=preview,
        preview_fps=float(rec_cfg.get("preview_fps", 15)),
        jpeg_quality=int(rec_cfg.get("jpeg_quality", 95)),
        robot_can=str(cfg.get("robot", {}).get("can", "can0")),
        notes=args.notes or "PiPER 手眼标定采集（eye-in-hand，机械臂只读）",
    ).open()
    corner_cache: dict[int, tuple] = {}
    last_detected: tuple[bool, object, dict] = (False, None, {"n": 0})
    frame_index = 0
    frame_times: deque[float] = deque(maxlen=60)
    last_robot_ns = 0
    message = ""
    needs_selection = False
    start_time = time.monotonic()
    print(f"[collect] session: {session}")
    print("[collect] 按键: r 录制开关 / s 或空格 保存关键帧 / k 筛选 / q 或 ESC 退出")
    try:
        camera.start()  # type: ignore[attr-defined]
        intrinsics = fake_intrinsics if fake_intrinsics is not None else camera.intrinsics  # type: ignore[attr-defined]
        # 相机型号/序列号写入 metadata.json（真实驱动提供 device_info）
        device_info = getattr(camera, "device_info", None)
        if isinstance(device_info, dict):
            recorder.camera_model = str(device_info.get("name") or device_info.get("model") or "")
            recorder.camera_serial = str(device_info.get("serial") or "")
        recorder.set_intrinsics(intrinsics)
        arm.start()  # type: ignore[attr-defined]
        print(f"[collect] 相机内参: fx={intrinsics.fx:.2f} fy={intrinsics.fy:.2f} "
              f"cx={intrinsics.cx:.2f} cy={intrinsics.cy:.2f}")
        # 首帧 warmup：OrbbecCamera 首次 read() 有约 0.27s 的 cv2 解码初始化开销，先丢弃
        for _ in range(3):
            warmup = camera.read(timeout=2.0)  # type: ignore[attr-defined]
            if warmup is not None:
                break
        if args.auto_record:
            recorder.start_recording()

        while not _STOP:
            frame = camera.read(timeout=1.0)  # type: ignore[attr-defined]
            if frame is None:
                if args.duration and time.monotonic() - start_time >= args.duration:
                    break
                continue
            frame_times.append(time.monotonic())
            elapsed = time.monotonic() - start_time
            # 1) 机械臂原始样本：全部落盘（200 Hz），供离线同步/静止判定
            samples = arm.samples_since(last_robot_ns)  # type: ignore[attr-defined]
            if samples:
                recorder.append_robot_samples(samples)
                sync.extend(samples)
                last_robot_ns = int(samples[-1].host_ns)
            # 2) 角点检测：录制期间每 detect_every 帧检测一次，保证录制帧率接近相机帧率
            #    （GUI 显示/手动保存不受影响：显示沿用最近结果，保存时按需补检测）
            frame_index += 1
            do_detect = (not recorder.recording) or (frame_index % detect_every == 0)
            corners_ok, corners, meta = False, None, {"n": 0}
            if do_detect:
                corners_ok, corners, meta = detect_corners(frame.bgr, board_size)
            last_detected = (corners_ok, corners, meta) if do_detect else last_detected
            sync_result = sync.sync(frame.host_ns)
            seq: int | None = None
            if recorder.recording:
                seq = recorder.record_frame(frame, None)
                if seq is not None:
                    corner_cache[seq] = (corners_ok, corners, meta)
            # 3) 界面状态与按键
            steady = arm.is_steady() if hasattr(arm, "is_steady") else None  # type: ignore[attr-defined]
            fps = 0.0
            if len(frame_times) >= 2:
                span = frame_times[-1] - frame_times[0]
                fps = (len(frame_times) - 1) / span if span > 0 else 0.0
            shown_n = int(meta.get("n", 0)) if corners_ok else int(last_detected[2].get("n", 0))
            status = OverlayStatus(
                corners_n=shown_n, corners_total=required,
                recording=recorder.recording, recorded_frames=recorder.recorded_frames,
                steady=bool(steady) if steady is not None else None,
                sync_dt_ms=sync_result.dt_ms if sync_result.state is not None else None,
                keyframes_saved=recorder.keyframes_saved, fps=fps, message=message,
            )
            action = None
            if viewer is not None:
                shown_ok, shown_corners, _shown_meta = (
                    (corners_ok, corners, meta) if corners_ok else last_detected)
                action = viewer.show(frame.bgr, shown_corners if shown_ok else None, status)
            # 4) 按键动作分发
            if action == "quit":
                break
            if action == "toggle_record":
                if recorder.recording:
                    recorder.stop_recording()
                    needs_selection = True
                    message = "REC stopped, selecting..."
                    message = _run_selection(session, cfg, recorder, corner_cache)
                    needs_selection = False
                else:
                    recorder.start_recording()
                    message = "REC started"
            elif action == "save_keyframe":
                if not corners_ok:  # 当前帧未做检测（录制降频），保存前补检测
                    corners_ok, corners, meta = detect_corners(frame.bgr, board_size)
                message = _manual_save(recorder, frame, sync, corners, corners_ok, cfg, seq)
                print(f"[collect] {message}")
            elif action == "select":
                message = _run_selection(session, cfg, recorder, corner_cache)
                print(f"[collect] {message}")
            if args.status_interval > 0 and (frame_index % max(1, int(
                    args.status_interval * max(fps, 1.0))) == 0):
                print(f"[HUD] corners={status.corners_n}/{status.corners_total} "
                      f"rec={status.recorded_frames} steady={status.steady} "
                      f"sync={status.sync_dt_ms if status.sync_dt_ms is None else round(status.sync_dt_ms, 2)}ms "
                      f"keyframes={status.keyframes_saved} fps={status.fps:.1f}", flush=True)
            if args.duration and elapsed >= args.duration:
                print(f"[collect] 到达 --duration {args.duration}s，自动退出")
                break
    except KeyboardInterrupt:
        print("\n[collect] 收到 Ctrl-C，安全退出中...")
    finally:
        # 无论异常/中断都保证数据落盘
        try:
            if recorder.recording:
                recorder.stop_recording()
                needs_selection = True
            if needs_selection and not args.no_select and recorder.recorded_frames > 0:
                print("[collect] 退出前自动筛选关键帧...")
                print(f"[collect] {_run_selection(session, cfg, recorder, corner_cache)}")
        finally:
            recorder.close()
            for device in (camera, arm):
                try:
                    device.stop()  # type: ignore[attr-defined]
                except Exception:  # noqa: BLE001 - 关闭阶段不抛错
                    pass
            if viewer is not None:
                viewer.close()
    print(f"[collect] 完成。session={session} 录制帧={recorder.recorded_frames} "
          f"关键帧={recorder.keyframes_saved}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI 入口。"""
    args = parse_args(argv)
    try:
        return run(args)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - 顶层错误提示
        print(f"[collect] 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
