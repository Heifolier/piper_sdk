"""`python3 -m acquisition.keyframe_selector --selftest` 的合成数据自检实现。

构造一个物理自洽的合成 session（不依赖相机/机械臂）：
- 45 个“机械臂静止 hold”，每个 hold 位姿不同（位置/姿态/棋盘距离/图像覆盖各不相同）
- 8 帧运动模糊（清晰度应被拒）
- 6 帧角点不完整（应被拒）
- 10 帧与已选帧重复（重复抑制）
- 10 帧机械臂正在运动（静止性判定应被拒）
- 5 帧机械臂样本时间窗缺失（同步误差应被拒）
然后走完整链路：Recorder 落盘 -> Synchronizer 离线重建 -> 关键帧筛选 -> keyframes/ 校验。
"""
from __future__ import annotations

import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from acquisition import fakes
from acquisition.keyframe_selector import load_config, select_from_session
from acquisition.recorder import Recorder
from acquisition.synchronizer import Synchronizer

WIDTH, HEIGHT = 640, 480
N_GOOD = 45
N_BLUR = 8
N_CUT = 6
N_DUP = 10
N_MOVING = 10
N_SYNC = 5
POLL_HZ = 200.0
HOLD_S = 0.7
GAP_S = 0.3
GOOD_OFFSET_S = 0.35   # 好帧落在 hold 中心（窗口 ±0.3s 不出 hold）

_SAMPLE_KEYS = {"seq", "host_ns", "image", "corners_file", "robot", "quality", "sync_dt_ms"}
_ROBOT_KEYS = {"joints_deg", "end_pose", "host_ns"}
_END_POSE_KEYS = {"x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"}
_QUALITY_KEYS = {"total", "corners", "sharpness", "steady", "sync", "position",
                 "orientation", "coverage", "distance", "repeat", "lap_var", "n_corners"}


class _Checker:
    """简易断言器：累计失败数，最后决定退出码。"""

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

    def close(self, name: str) -> bool:
        if self.failures:
            print(f"\n[selftest] {name}: {len(self.failures)} 项失败，{self.passed} 项通过")
            for item in self.failures:
                print(f"  - {item}")
            return False
        print(f"\n[selftest] {name}: 全部 {self.passed} 项通过")
        return True


def _arm_pose(k: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """第 k 个 hold 的机械臂关节角/末端位姿（模拟人工拖拽示教到的不同位姿）。"""
    angle = 2.0 * math.pi * k / N_GOOD
    joints = (
        3.4 + 6.0 * math.sin(angle),
        -0.6 + 8.0 * math.sin(2.0 * angle + 0.4),
        1.2 + 5.0 * math.cos(angle * 1.3),
        34.4 + 12.0 * math.sin(angle * 0.7 + 1.0),
        -7.3 + 10.0 * math.cos(angle * 1.7),
        7.5 + 14.0 * math.sin(angle * 2.2),
    )
    pose = (
        300.0 + 45.0 * math.sin(angle),
        15.0 + 35.0 * math.cos(angle * 1.3),
        190.0 + 30.0 * math.sin(2.0 * angle + 0.7),
        179.0 + 18.0 * math.sin(angle * 1.1),
        0.4 + 15.0 * math.cos(angle * 1.6),
        -37.0 + 20.0 * math.sin(angle * 1.9),
    )
    return joints, pose


def _board_pose(k: int, intr) -> tuple[np.ndarray, np.ndarray]:
    """第 k 帧的棋盘位姿（保证板面完整落在画面内）。"""
    z = 0.62 + 0.13 * ((k % 5) / 4.0)
    rvec = np.array([20.0 * math.sin(k * 0.8),
                     18.0 * math.cos(k * 0.53),
                     25.0 * math.sin(k * 0.37 + 0.3)])
    center = np.array([0.11 * math.sin(2.0 * math.pi * k / 9.0),
                       0.09 * math.cos(2.0 * math.pi * k / 7.0),
                       z])
    for _ in range(15):
        tvec = fakes.pose_from_center(rvec, center)
        proj = fakes.project_board_corners(intr, rvec, tvec)
        if (proj[:, 0].min() > 25 and proj[:, 0].max() < WIDTH - 25
                and proj[:, 1].min() > 25 and proj[:, 1].max() < HEIGHT - 25):
            return rvec, tvec
        rvec = rvec * 0.85
        center = np.array([center[0] * 0.9, center[1] * 0.9, center[2] * 1.06])
    raise RuntimeError("无法生成完整落在画面内的合成棋盘位姿")


def _hold_times() -> list[tuple[float, float, tuple, tuple]]:
    """45 个静止 hold 的时间区间与位姿。"""
    holds = []
    for k in range(N_GOOD):
        start = 1.0 + k * (HOLD_S + GAP_S)
        joints, pose = _arm_pose(k)
        holds.append((start, start + HOLD_S, joints, pose))
    return holds


def _build_frame_specs(intr) -> list[dict]:
    """生成所有帧的 (时间, 图像, 标签)。"""
    holds = _hold_times()
    good_images: list[np.ndarray] = []
    for k in range(N_GOOD):
        rvec, tvec = _board_pose(k, intr)
        good_images.append(fakes.render_chessboard(intr, rvec, tvec))
    specs: list[dict] = []

    # 1) 好帧：每个 hold 中心一帧
    for k in range(N_GOOD):
        specs.append({"t": holds[k][0] + GOOD_OFFSET_S, "image": good_images[k], "tag": "good"})
    # 2) 运动模糊帧：高斯模糊各向同性，自适应加大直到 Laplacian 方差明显低于阈值
    for j in range(N_BLUR):
        k = (j * 5) % N_GOOD
        rvec, tvec = _board_pose(k, intr)
        image = fakes.render_chessboard(intr, rvec, tvec)
        kernel = 7
        while kernel <= 61:
            blurred = cv2.GaussianBlur(image, (kernel, kernel), 0)
            gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
            if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 40.0:
                image = blurred
                break
            kernel += 6
        specs.append({"t": holds[j][0] + 0.2, "image": image, "tag": "blur"})
    # 3) 角点不完整帧：棋盘推出画面
    for j in range(N_CUT):
        k = (j * 7 + 3) % N_GOOD
        rvec, tvec = _board_pose(k, intr)
        specs.append({"t": holds[10 + j][0] + 0.2,
                      "image": fakes.render_chessboard(intr, rvec, tvec, margin_out=True),
                      "tag": "cut"})
    # 4) 重复帧：与第 j 个好帧图像完全相同、位姿相同
    for j in range(N_DUP):
        specs.append({"t": holds[j][0] + 0.55, "image": good_images[j], "tag": "dup"})
    # 5) 机械臂运动帧：落在两个 hold 之间的运动段
    for j in range(N_MOVING):
        gap_hold = (30 + j) % N_GOOD
        specs.append({"t": holds[gap_hold][1] + GAP_S / 2.0,
                      "image": good_images[(j * 3 + 5) % N_GOOD], "tag": "moving"})
    # 6) 同步超限帧：图像时刻附近没有机械臂样本
    for j in range(N_SYNC):
        specs.append({"t": holds[40 + j][0] + 0.55,
                      "image": good_images[(j * 4 + 2) % N_GOOD], "tag": "sync"})
    specs.sort(key=lambda item: item["t"])
    return specs


def _robot_samples(t0_ns: int, total_s: float, sync_windows: Sequence[float]) -> list:
    """按 200 Hz 生成合成机械臂样本（含静止 hold 与运动段）。"""
    holds = _hold_times()
    rng = np.random.default_rng(20261126)
    states = []
    step = 1.0 / POLL_HZ
    t = 0.0
    while t <= total_s:
        if any(abs(t - center) < 0.13 for center in sync_windows):
            t += step
            continue
        current = None
        for hold in holds:
            if hold[0] <= t <= hold[1]:
                current = hold
                break
        if current is not None:
            joints = np.asarray(current[2], dtype=np.float64)
            pose = np.asarray(current[3], dtype=np.float64)
            joints = joints + rng.normal(0.0, 0.01, 6)
            pose = pose + rng.normal(0.0, 0.01, 6)
        else:
            joints, pose = _interpolated_pose(holds, t, rng)
        states.append(fakes.make_robot_state(t0_ns + int(t * 1e9), joints, pose))
        t += step
    return states


def _interpolated_pose(holds: Sequence[tuple], t: float, rng: np.random.Generator):
    """运动段：在相邻 hold 位姿之间插值并叠加摆动，确保“运动”可判定。"""
    previous = holds[0]
    following = holds[-1]
    for index in range(len(holds) - 1):
        if holds[index][1] < t < holds[index + 1][0]:
            previous, following = holds[index], holds[index + 1]
            break
    span = max(following[0] - previous[1], 1e-6)
    ratio = float(np.clip((t - previous[1]) / span, 0.0, 1.0))
    joints = np.asarray(previous[2]) * (1 - ratio) + np.asarray(following[2]) * ratio
    pose = np.asarray(previous[3]) * (1 - ratio) + np.asarray(following[3]) * ratio
    wave = math.sin(t * 25.0)
    joints = joints + 3.0 * wave
    pose = pose + 4.0 * wave
    joints = joints + rng.normal(0.0, 0.01, 6)
    pose = pose + rng.normal(0.0, 0.01, 6)
    return joints, pose


def _build_session(session: Path, intr) -> tuple[list[dict], int]:
    """用 Recorder 把合成数据写成标准 session；返回 (帧规格列表, 机械臂样本数)。"""
    specs = _build_frame_specs(intr)
    holds = _hold_times()
    total_s = holds[-1][1] + GAP_S + 0.5
    sync_windows = [spec["t"] for spec in specs if spec["tag"] == "sync"]
    t0_ns = time.monotonic_ns()
    states = _robot_samples(t0_ns, total_s, sync_windows)
    recorder = Recorder(session, board_cols=10, board_rows=7, square_m=0.030,
                        notes="selftest 合成数据", preview=False).open()
    recorder.set_intrinsics(intr)
    recorder.start_recording()
    tags: list[str] = []
    try:
        for seq, spec in enumerate(specs):
            frame = fakes.make_camera_frame(spec["image"], t0_ns + int(spec["t"] * 1e9), 0, seq)
            recorder.record_frame(frame, None)
            tags.append(spec["tag"])
        recorder.append_robot_samples(states)
    finally:
        recorder.stop_recording()
        recorder.close()
    return specs, len(states)


# ---------------------------------------------------------------------------
# 文件级校验
# ---------------------------------------------------------------------------
def _read_csv_rows(path: Path, header: Sequence[str]) -> list[dict]:
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        actual = reader.fieldnames or []
    if list(actual) != list(header):
        raise AssertionError(f"{path.name} 表头不符: {actual} != {list(header)}")
    return rows


def _validate_raw(session: Path, frame_count: int, robot_count: int,
                  check: "_Checker") -> None:
    """校验 raw/ 目录结构与 CSV 内容。"""
    import json

    rgb_header = ["seq", "host_ns", "dev_ts_us", "filename"]
    joint_header = ["seq", "host_ns", "j1_deg", "j2_deg", "j3_deg",
                    "j4_deg", "j5_deg", "j6_deg", "gripper_mm"]
    pose_header = ["seq", "host_ns", "x_mm", "y_mm", "z_mm",
                   "rx_deg", "ry_deg", "rz_deg", "ctrl_mode", "arm_status", "motion_status"]
    rgb_rows = _read_csv_rows(session / "raw" / "rgb_index.csv", rgb_header)
    joint_rows = _read_csv_rows(session / "raw" / "joint_states.csv", joint_header)
    pose_rows = _read_csv_rows(session / "raw" / "end_effector_poses.csv", pose_header)
    check.check(len(rgb_rows) == frame_count, f"rgb_index.csv 行数={len(rgb_rows)} 期望 {frame_count}")
    check.check(len(joint_rows) == robot_count, f"joint_states.csv 行数={len(joint_rows)} 期望 {robot_count}")
    check.check(len(pose_rows) == robot_count, f"end_effector_poses.csv 行数={len(pose_rows)} 期望 {robot_count}")
    check.check(all((session / row["filename"]).exists() for row in rgb_rows),
                "rgb_index.csv 引用的 JPEG 全部存在")
    check.check((session / "camera_intrinsics.yaml").exists(), "camera_intrinsics.yaml 存在")
    meta = json.loads((session / "metadata.json").read_text(encoding="utf-8"))
    check.check(set(meta) == {"created_at", "camera", "robot", "board", "notes"},
                "metadata.json 字段集合符合契约")
    check.check(meta["board"] == {"cols": 10, "rows": 7, "square_m": 0.030},
                "metadata.json board 参数正确")
    check.check(set(meta["camera"]["intrinsics"]) == {
        "width", "height", "fx", "fy", "cx", "cy", "distortion_model",
        "k1", "k2", "p1", "p2", "k3"}, "metadata 内参字段符合契约")
    # 离线同步重建可用性
    sync = Synchronizer.from_session(session)
    check.check(len(sync) > 0, "Synchronizer.from_session 成功重建机械臂样本")
    first_host_ns = int(rgb_rows[0]["host_ns"])
    result = sync.sync(first_host_ns)
    check.check(result.ok and result.dt_ms <= 30.0,
                f"离线同步 dt_ms={result.dt_ms:.2f} <= 30")


def _validate_keyframes(session: Path, selected: Sequence, check: "_Checker") -> None:
    """校验 keyframes/ 目录与 samples.json / corners JSON 的字段。"""
    import json

    kf_dir = session / "keyframes"
    samples = json.loads((kf_dir / "samples.json").read_text(encoding="utf-8"))
    check.check(len(samples) == len(selected), f"samples.json 条目={len(samples)} 与筛选结果一致")
    good_tags = [cand.quality["n_corners"] == 70 and cand.quality["steady"] == 1.0
                 for cand in selected]
    check.check(all(good_tags), "所有入选关键帧 70 角点且机械臂静止")
    check.check(all(cand.sync_dt_ms <= 30.0 for cand in selected), "所有入选关键帧 sync_dt_ms <= 30")
    images = sorted((kf_dir / "images").glob("*.jpg"))
    corners_files = sorted((kf_dir / "corners").glob("*.json"))
    check.check(len(images) == len(samples), f"keyframes/images 数量={len(images)}")
    check.check(len(corners_files) == len(samples), f"keyframes/corners 数量={len(corners_files)}")
    for sample in samples:
        if set(sample) != _SAMPLE_KEYS:
            check.check(False, f"samples.json 字段集合不符: {sorted(set(sample) ^ _SAMPLE_KEYS)}")
            break
        if set(sample["robot"]) != _ROBOT_KEYS or len(sample["robot"]["joints_deg"]) != 6:
            check.check(False, "sample.robot 字段/关节数不符")
            break
        if set(sample["robot"]["end_pose"]) != _END_POSE_KEYS:
            check.check(False, "sample.robot.end_pose 字段不符")
            break
        if not _QUALITY_KEYS.issubset(set(sample["quality"])):
            check.check(False, "quality 分项字段缺失")
            break
        if not (session / sample["image"]).exists() or not (session / sample["corners_file"]).exists():
            check.check(False, f"sample 引用文件缺失: {sample['seq']}")
            break
    else:
        check.check(True, "samples.json 每个条目字段/引用文件均符合契约")
    corners_ok = True
    for path in corners_files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if set(doc) != {"image", "corners", "grid"} or len(doc["corners"]) != 70 or len(doc["grid"]) != 70:
            corners_ok = False
            break
    check.check(corners_ok, "corners/*.json 含 image/corners(70)/grid(70)")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_selftest(keep_temp: bool = False) -> int:
    """执行自检，返回进程退出码（0 = 全部通过）。"""
    print("[selftest] 生成合成 session（45 hold + 模糊/截断/重复/运动/失同步帧）...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="kf_selftest_"))
    session = tmp_dir / "session_selftest"
    intr = fakes.make_intrinsics(WIDTH, HEIGHT)
    try:
        specs, robot_count = _build_session(session, intr)
        tags = [spec["tag"] for spec in specs]
        cfgs = load_config()
        print(f"[selftest] session 已生成: {session}（{len(tags)} 帧，{robot_count} 个机械臂样本）")
        # 清晰度阈值自检：保证合成模糊帧确实低于阈值
        blur_ok = True
        for spec in specs:
            if spec["tag"] == "blur":
                gray = cv2.cvtColor(spec["image"], cv2.COLOR_BGR2GRAY)
                if float(cv2.Laplacian(gray, cv2.CV_64F).var()) >= cfgs["keyframes"]["lap_var_min"]:
                    blur_ok = False
        checker = _Checker()
        checker.check(blur_ok, "合成模糊帧 Laplacian 方差低于 lap_var_min 阈值")

        result = select_from_session(session, config=cfgs, save=True, verbose=True)
        selected = result.selected
        stats = result.stats
        tags_by_seq = dict(enumerate(tags))
        selected_tags = [tags_by_seq.get(cand.seq, "?") for cand in selected]
        kf = cfgs["keyframes"]
        checker.check(int(kf["target_min"]) <= len(selected) <= int(kf["target_max"]),
                      f"入选关键帧数={len(selected)} 落在 [{kf['target_min']}, {kf['target_max']}]")
        checker.check(all(tag == "good" for tag in selected_tags),
                      f"入选帧全部来自好帧（实际标签集合={sorted(set(selected_tags))}）")
        checker.check(stats["rejected_corners"] + stats["rejected_sharpness"] >= N_BLUR,
                      "模糊/截断帧被清晰度或角点门槛拒绝")
        checker.check(stats["rejected_corners"] >= N_CUT, "角点不完整帧被拒绝")
        checker.check(stats["rejected_steady"] >= N_MOVING, "机械臂运动帧被静止性判定拒绝")
        checker.check(stats["rejected_sync"] >= N_SYNC, "同步超限帧被时间同步门槛拒绝")
        checker.check(stats["position_spread_mm"] >= 100.0,
                      f"末端位置跨度={stats['position_spread_mm']} mm >= 100")
        checker.check(stats["axis_spread_deg"] >= 20.0,
                      f"旋转轴跨度={stats['axis_spread_deg']} deg >= 20")
        checker.check(stats["distance_range_mm"] >= 80.0,
                      f"棋盘距离跨度={stats['distance_range_mm']} mm >= 80")
        checker.check(stats["coverage_cells"] >= 4,
                      f"图像覆盖分区数={stats['coverage_cells']} >= 4")
        checker.check(stats["sync_dt_max_ms"] <= float(kf["sync_dt_ms_max"]),
                      f"入选帧最大同步误差={stats['sync_dt_max_ms']} ms")
        _validate_raw(session, len(tags), robot_count, checker)
        _validate_keyframes(session, selected, checker)
        ok = checker.close("关键帧筛选自检")
        return 0 if ok else 1
    finally:
        if not keep_temp:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            print(f"[selftest] 临时 session 保留在: {session}")
