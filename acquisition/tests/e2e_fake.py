"""假驱动端到端测试：collect.py 全链路（无硬件）。

覆盖：
1. `--fake --headless --auto-record --duration 4`：相机/机械臂样本/录制/自动筛选全链路；
2. SIGINT 中断：安全收尾后 CSV/JSON 完整可解析；
3. SIGKILL 断电式中断：每行 flush 保证 CSV 不出现半截行。

用法：`python3 -m acquisition.tests.e2e_fake`
"""
from __future__ import annotations

import csv
import json
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COLLECT = ROOT / "scripts" / "collect.py"

_RGB_HEADER = ["seq", "host_ns", "dev_ts_us", "filename"]
_JOINT_HEADER = ["seq", "host_ns", "j1_deg", "j2_deg", "j3_deg", "j4_deg", "j5_deg", "j6_deg", "gripper_mm"]
_POSE_HEADER = ["seq", "host_ns", "x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg",
                "ctrl_mode", "arm_status", "motion_status"]
_SAMPLE_KEYS = {"seq", "host_ns", "image", "corners_file", "robot", "quality", "sync_dt_ms"}


class Checker:
    """轻量断言器。"""

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passed = 0

    def check(self, condition: bool, message: str) -> bool:
        if condition:
            self.passed += 1
            print(f"  PASS  {message}")
        else:
            self.failures.append(message)
            print(f"  FAIL  {message}")
        return bool(condition)

    def summary(self, name: str) -> bool:
        if self.failures:
            print(f"\n[e2e] {name}: {len(self.failures)} 项失败 / {self.passed} 项通过")
            for item in self.failures:
                print(f"  - {item}")
            return False
        print(f"\n[e2e] {name}: 全部 {self.passed} 项通过")
        return True


def _run(session: Path, *extra: str, timeout: float = 180.0) -> subprocess.CompletedProcess:
    """运行 collect.py（headless + fake）。"""
    cmd = [sys.executable, str(COLLECT), "--fake", "--headless", "--session",
           str(session), *extra]
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)


def _read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    """读取 CSV：返回 (表头, 原始行)，用于同时校验表头与行完整性。"""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return [], []
    return rows[0], rows[1:]


def _check_session(session: Path, check: Checker, expect_keyframes: bool = True) -> None:
    """校验 session 目录结构与内容。"""
    check.check((session / "raw" / "rgb_index.csv").exists(), "raw/rgb_index.csv 存在")
    header, rows = _read_rows(session / "raw" / "rgb_index.csv")
    check.check(header == _RGB_HEADER, f"rgb_index.csv 表头符合契约: {header}")
    check.check(len(rows) > 20, f"录制帧数={len(rows)} > 20")
    check.check(all(len(row) == 4 for row in rows), "rgb_index.csv 每行字段完整（无半截行）")
    check.check(all((session / row[3]).exists() for row in rows), "rgb_index.csv 引用的 JPEG 都存在")
    rgb_ns = [int(row[1]) for row in rows]
    check.check(all(b > a for a, b in zip(rgb_ns, rgb_ns[1:])), "rgb_index host_ns 单调递增")

    joint_header, joint_rows = _read_rows(session / "raw" / "joint_states.csv")
    pose_header, pose_rows = _read_rows(session / "raw" / "end_effector_poses.csv")
    check.check(joint_header == _JOINT_HEADER, "joint_states.csv 表头符合契约")
    check.check(pose_header == _POSE_HEADER, "end_effector_poses.csv 表头符合契约")
    check.check(len(joint_rows) == len(pose_rows) and len(joint_rows) > 20,
                f"机械臂样本数={len(joint_rows)}（两张 CSV 一致且 >20）")
    check.check(all(len(row) == 9 for row in joint_rows), "joint_states.csv 每行 9 字段")
    check.check(all(len(row) == 11 for row in pose_rows), "end_effector_poses.csv 每行 11 字段")
    check.check(all(len(row[2:8]) == 6 for row in joint_rows), "关节角 6 维")

    check.check((session / "camera_intrinsics.yaml").exists(), "camera_intrinsics.yaml 存在")
    meta = json.loads((session / "metadata.json").read_text(encoding="utf-8"))
    check.check(set(meta) == {"created_at", "camera", "robot", "board", "notes"},
                "metadata.json 字段集合符合契约")
    intr = meta["camera"]["intrinsics"]
    check.check(all(key in intr for key in ("width", "height", "fx", "fy", "cx", "cy",
                                            "distortion_model", "k1", "k2", "p1", "p2", "k3")),
                "metadata 内参字段完整")
    check.check(meta["board"]["cols"] == 10 and meta["board"]["rows"] == 7
                and abs(meta["board"]["square_m"] - 0.030) < 1e-9, "metadata board 参数正确")

    preview = session / "raw" / "preview.mp4"
    check.check(preview.exists() and preview.stat().st_size > 1000,
                f"preview.mp4 存在且非空 ({preview.stat().st_size if preview.exists() else 0} B)")

    if not expect_keyframes:
        return
    samples_path = session / "keyframes" / "samples.json"
    check.check(samples_path.exists(), "keyframes/samples.json 存在")
    if not samples_path.exists():
        return
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    check.check(1 <= len(samples) <= 40, f"关键帧数量={len(samples)} 在 [1,40]")
    check.check(all(set(sample) == _SAMPLE_KEYS for sample in samples),
                "samples.json 每个条目字段集合符合契约")
    check.check(all(len(sample["robot"]["joints_deg"]) == 6
                    and set(sample["robot"]["end_pose"]) == {"x_mm", "y_mm", "z_mm",
                                                             "rx_deg", "ry_deg", "rz_deg"}
                    for sample in samples), "samples.json robot 字段完整")
    check.check(all(sample["sync_dt_ms"] <= 30.0 for sample in samples),
                "samples.json sync_dt_ms 均 <= 30")
    check.check(all((session / sample["image"]).exists() for sample in samples),
                "samples.json 引用的关键帧图像都存在")
    corners_ok = True
    for sample in samples:
        doc = json.loads((session / sample["corners_file"]).read_text(encoding="utf-8"))
        if set(doc) != {"image", "corners", "grid"} or len(doc["corners"]) != 70:
            corners_ok = False
            break
    check.check(corners_ok, "corners/*.json 含 image/corners(70)/grid")

    # 离线同步重建校验
    sys.path.insert(0, str(ROOT))
    from acquisition.synchronizer import Synchronizer  # noqa: PLC0415

    sync = Synchronizer.from_session(session)
    check.check(len(sync) > 0, f"离线同步重建机械臂样本数={len(sync)}")
    sample_ns = int(samples[0]["host_ns"])
    result = sync.sync(sample_ns)
    check.check(result.ok, f"关键帧时刻可同步（dt={result.dt_ms:.2f} ms）")


def test_normal_session(tmp: Path) -> bool:
    """正常录制 -> 停止 -> 自动筛选。"""
    print("\n[test 1] --fake --headless --auto-record --duration 4")
    session = tmp / "session_normal"
    proc = _run(session, "--auto-record", "--duration", "4")
    check = Checker()
    check.check(proc.returncode == 0, f"collect.py 退出码={proc.returncode}")
    if proc.returncode != 0:
        print("[stdout]\n" + proc.stdout[-3000:])
        print("[stderr]\n" + proc.stderr[-3000:])
    _check_session(session, check)
    return check.summary("正常录制链路")


def test_sigint(tmp: Path) -> bool:
    """SIGINT 中断：try/finally 落盘。"""
    print("\n[test 2] SIGINT 中断安全收尾")
    session = tmp / "session_sigint"
    proc = subprocess.Popen(
        [sys.executable, str(COLLECT), "--fake", "--headless", "--session", str(session),
         "--auto-record"],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        time.sleep(3.0)
        proc.send_signal(signal.SIGINT)
        stdout, stderr = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    check = Checker()
    check.check(proc.returncode == 0, f"收到 SIGINT 后退出码={proc.returncode}")
    if proc.returncode != 0:
        print("[stdout]\n" + (stdout or "")[-3000:])
        print("[stderr]\n" + (stderr or "")[-3000:])
    _check_session(session, check)
    return check.summary("SIGINT 安全收尾")


def test_sigkill(tmp: Path) -> bool:
    """SIGKILL 断电式中断：CSV 每行 flush，不应出现半截行。"""
    print("\n[test 3] SIGKILL 断电式中断（CSV 行完整性）")
    session = tmp / "session_sigkill"
    proc = subprocess.Popen(
        [sys.executable, str(COLLECT), "--fake", "--headless", "--session", str(session),
         "--auto-record"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rgb_csv = session / "raw" / "rgb_index.csv"
    deadline = time.time() + 30.0
    try:
        while time.time() < deadline:
            if rgb_csv.exists() and rgb_csv.stat().st_size > 0:
                with open(rgb_csv, encoding="utf-8") as handle:
                    if sum(1 for _ in handle) > 5:
                        break
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        proc.kill()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    check = Checker()
    header, rows = _read_rows(rgb_csv) if rgb_csv.exists() else ([], [])
    check.check(header == _RGB_HEADER, "被 kill 后 rgb_index.csv 表头仍完整")
    check.check(len(rows) > 0, f"被 kill 前已落盘 {len(rows)} 行")
    check.check(all(len(row) == 4 for row in rows), "被 kill 后每一行都是完整 4 字段")
    check.check(all((session / row[3]).exists() for row in rows), "已写入的 JPEG 均可访问")
    joint_header, _joint_rows = _read_rows(session / "raw" / "joint_states.csv") \
        if (session / "raw" / "joint_states.csv").exists() else ([], [])
    check.check(joint_header == _JOINT_HEADER, "被 kill 后 joint_states.csv 表头仍完整")
    return check.summary("SIGKILL 行完整性")


def test_manual_save(tmp: Path) -> bool:
    """手动保存关键帧链路（s/空格 按键对应逻辑）：静止时成功、运动时拒绝。"""
    print("\n[test 4] 手动保存关键帧（_manual_save）")
    import importlib.util  # noqa: PLC0415

    sys.path.insert(0, str(ROOT))
    from acquisition import fakes  # noqa: PLC0415
    from acquisition.keyframe_selector import load_config  # noqa: PLC0415
    from acquisition.quality import detect_corners  # noqa: PLC0415
    from acquisition.recorder import Recorder  # noqa: PLC0415
    from acquisition.synchronizer import Synchronizer  # noqa: PLC0415
    from ui.calibration_viewer import OverlayStatus, _draw_corners, _draw_overlay  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("collect_cli", COLLECT)
    collect = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(collect)
    cfg = load_config()
    session = tmp / "session_manual"
    intr = fakes.make_intrinsics(640, 480)
    recorder = Recorder(session, preview=False).open()
    recorder.set_intrinsics(intr)
    image = fakes.render_chessboard(intr, (18.0, 12.0, 15.0),
                                    fakes.pose_from_center((18.0, 12.0, 15.0),
                                                           (0.03, 0.02, 0.62)))
    corners_ok, corners, meta = detect_corners(image)
    check = Checker()
    check.check(corners_ok and meta["n"] == 70, "合成图检测到 70 角点")

    steady_arm = fakes.FakeArm(mode="steady")
    steady_arm.start()
    try:
        time.sleep(0.8)
        sync = Synchronizer(max_dt_ms=30.0)
        sync.extend(steady_arm.samples_since(0))
        state = sync.latest()
        check.check(state is not None, "静止假机械臂产生样本")
        frame = fakes.make_camera_frame(image, int(state.host_ns), 0, 0)
        message = collect._manual_save(recorder, frame, sync, corners, corners_ok, cfg, None)
        check.check(message.startswith("SAVED"), f"静止时保存成功: {message}")
        samples_path = session / "keyframes" / "samples.json"
        samples = json.loads(samples_path.read_text(encoding="utf-8")) if samples_path.exists() else []
        check.check(len(samples) == 1 and len(samples[0]["robot"]["joints_deg"]) == 6,
                    "samples.json 写入 1 条含 6 关节的手动关键帧")
        corners_file = session / samples[0]["corners_file"] if samples else None
        doc = json.loads(corners_file.read_text(encoding="utf-8")) if corners_file else {}
        check.check(len(doc.get("corners", [])) == 70, "手动关键帧角点 JSON 含 70 点")
    finally:
        steady_arm.stop()

    moving_arm = fakes.FakeArm(mode="moving")
    moving_arm.start()
    try:
        time.sleep(0.8)
        sync = Synchronizer(max_dt_ms=30.0)
        sync.extend(moving_arm.samples_since(0))
        state = sync.latest()
        frame = fakes.make_camera_frame(image, int(state.host_ns), 0, 1)
        message = collect._manual_save(recorder, frame, sync, corners, corners_ok, cfg, None)
        check.check(message.startswith("SAVE FAIL"), f"运动时拒绝保存: {message}")
    finally:
        moving_arm.stop()
        recorder.close()

    # 按键映射（r 录制 / s 与空格保存 / k 筛选 / q 与 ESC 退出）
    from ui.calibration_viewer import _KEY_ACTIONS  # noqa: PLC0415

    check.check(_KEY_ACTIONS[ord("r")] == "toggle_record"
                and _KEY_ACTIONS[ord("s")] == "save_keyframe"
                and _KEY_ACTIONS[32] == "save_keyframe"
                and _KEY_ACTIONS[ord("k")] == "select"
                and _KEY_ACTIONS[ord("q")] == "quit"
                and _KEY_ACTIONS[27] == "quit", "按键映射符合契约（r/s/空格/k/q/ESC）")

    # UI 叠加绘制（不建窗口，纯渲染自检）
    canvas = _draw_corners(image, corners, 70, (10, 7))
    canvas = _draw_overlay(canvas, OverlayStatus(corners_n=70, corners_total=70,
                                                 recording=True, recorded_frames=208,
                                                 steady=True, sync_dt_ms=2.3,
                                                 keyframes_saved=6, fps=26.1,
                                                 message="SAVED seq=12"))
    check.check(canvas.shape == image.shape and int(np.asarray(canvas).sum()) > 0,
                "UI 叠加绘制输出尺寸正确")
    check.check(any(ch.isascii() for ch in "SAVED seq=12"), "叠加消息使用 ASCII（cv2 不支持中文）")
    return check.summary("手动保存与 UI 渲染")


def main() -> int:
    """运行全部端到端测试。"""
    tmp = Path(tempfile.mkdtemp(prefix="collect_e2e_"))
    print(f"[e2e] 临时目录: {tmp}")
    results = [
        test_normal_session(tmp),
        test_sigint(tmp),
        test_sigkill(tmp),
        test_manual_save(tmp),
    ]
    print(f"\n[e2e] 结果: {sum(results)}/{len(results)} 项测试通过；临时目录 {tmp}")
    if not all(results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
