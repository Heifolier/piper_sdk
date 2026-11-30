"""图像时间戳 <-> 机械臂样本对齐（CONTRACT 第 3 节 raw CSV 唯一时间基准为 host_ns）。

在线：采集循环把 `arm.samples_since()` 的样本喂给 `Synchronizer`，每帧调用 `sync()`。
离线：`Synchronizer.from_session(session_dir)` 从 raw/joint_states.csv 与
raw/end_effector_poses.csv 按 host_ns 合并重建，供关键帧筛选使用。
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np

from acquisition.geometry import pose_translation_distance_mm, rotation_angle_deg, rpy_deg_to_matrix

if TYPE_CHECKING:
    from drivers.piper_robot import RobotState


@dataclass(frozen=True)
class SyncResult:
    """一次同步结果：最近的机械臂样本 + 时间差。"""

    state: "RobotState | None"
    dt_ms: float          # |robot.host_ns - image.host_ns| / 1e6，无样本时为 inf
    ok: bool              # dt_ms <= 阈值

    @property
    def available(self) -> bool:
        """是否存在可用样本。"""
        return self.state is not None


def _to_float(value: str) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _robot_state_cls() -> type:
    """延迟获取 RobotState（真实驱动优先，未落地时退回 fakes 兜底定义）。"""
    try:
        from drivers.piper_robot import RobotState  # type: ignore
    except Exception:  # noqa: BLE001
        from acquisition.fakes import RobotState  # 兜底
    return RobotState


def load_session_states(session_dir: str | Path) -> list["RobotState"]:
    """从 session 的 raw CSV 重建机械臂样本列表（按 host_ns 升序、去重）。"""
    session = Path(session_dir)
    joint_csv = session / "raw" / "joint_states.csv"
    pose_csv = session / "raw" / "end_effector_poses.csv"
    merged: dict[int, dict] = {}
    if joint_csv.exists():
        with open(joint_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                host_ns = int(row["host_ns"])
                joints = tuple(float(row[f"j{i}_deg"]) for i in range(1, 7))
                merged.setdefault(host_ns, {})["joints"] = joints
                merged[host_ns]["gripper"] = _to_float(row.get("gripper_mm", ""))
    if pose_csv.exists():
        with open(pose_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                host_ns = int(row["host_ns"])
                merged.setdefault(host_ns, {}).update({
                    "x": float(row["x_mm"]), "y": float(row["y_mm"]), "z": float(row["z_mm"]),
                    "rx": float(row["rx_deg"]), "ry": float(row["ry_deg"]), "rz": float(row["rz_deg"]),
                    "ctrl_mode": int(row.get("ctrl_mode") or 0),
                    "arm_status": int(row.get("arm_status") or 0),
                    "motion_status": int(row.get("motion_status") or 0),
                })
    state_cls = _robot_state_cls()
    states: list["RobotState"] = []
    for host_ns in sorted(merged):
        item = merged[host_ns]
        if "joints" not in item or "x" not in item:
            continue
        states.append(state_cls(
            host_ns=host_ns,
            joints_deg=item["joints"],
            x_mm=item["x"], y_mm=item["y"], z_mm=item["z"],
            rx_deg=item["rx"], ry_deg=item["ry"], rz_deg=item["rz"],
            gripper_mm=item.get("gripper"),
            ctrl_mode=item.get("ctrl_mode", 0),
            arm_status=item.get("arm_status", 0),
            motion_status=item.get("motion_status", 0),
        ))
    return states


class Synchronizer:
    """维护机械臂样本时间序列，为任意图像 host_ns 找最近样本。"""

    def __init__(self, max_dt_ms: float = 30.0, history_s: float = 8.0) -> None:
        self.max_dt_ms = float(max_dt_ms)
        self.history_ns = int(history_s * 1e9)
        self._samples: list["RobotState"] = []
        self._host_ns: list[int] = []
        self._last_ns = 0

    # ------------------------------------------------------------------
    def add(self, state: "RobotState | None") -> bool:
        """加入一个样本；严格递增才接受，返回是否新增。"""
        if state is None:
            return False
        host_ns = int(state.host_ns)
        if self._host_ns and host_ns <= self._last_ns:
            return False
        self._samples.append(state)
        self._host_ns.append(host_ns)
        self._last_ns = host_ns
        self._trim()
        return True

    def extend(self, states: Iterable["RobotState | None"]) -> int:
        """批量加入样本，返回新增数量。"""
        added = 0
        for state in states:
            added += int(self.add(state))
        return added

    def _trim(self) -> None:
        if not self._samples:
            return
        cutoff = self._last_ns - self.history_ns
        index = 0
        while index < len(self._host_ns) and self._host_ns[index] < cutoff:
            index += 1
        if index > 0:
            del self._samples[:index]
            del self._host_ns[:index]

    # ------------------------------------------------------------------
    def sync(self, host_ns: int, max_dt_ms: float | None = None) -> SyncResult:
        """返回与 host_ns 最近的样本及时间差（ms）。"""
        if not self._host_ns:
            return SyncResult(state=None, dt_ms=math.inf, ok=False)
        index = _nearest_index(self._host_ns, int(host_ns))
        state = self._samples[index]
        dt_ms = abs(int(state.host_ns) - int(host_ns)) / 1e6
        limit = self.max_dt_ms if max_dt_ms is None else float(max_dt_ms)
        return SyncResult(state=state, dt_ms=dt_ms, ok=dt_ms <= limit)

    def __len__(self) -> int:
        """当前缓存的样本数量。"""
        return len(self._samples)

    def latest(self) -> "RobotState | None":
        """最近加入的样本。"""
        return self._samples[-1] if self._samples else None

    def samples_between(self, start_ns: int, end_ns: int) -> list["RobotState"]:
        """时间窗 [start_ns, end_ns] 内的样本（升序）。"""
        lo = _lower_bound(self._host_ns, int(start_ns))
        hi = _upper_bound(self._host_ns, int(end_ns))
        return self._samples[lo:hi]

    # ------------------------------------------------------------------
    def is_steady(self, host_ns: int, window_s: float = 0.3, joint_tol_deg: float = 0.15,
                  pose_tol_mm: float = 0.5, pose_tol_deg: float = 0.2) -> bool:
        """用 host_ns 前 window_s 内样本的抖动判定机械臂是否静止（离线用）。"""
        start_ns = int(host_ns - window_s * 1e9)
        window = self.samples_between(start_ns, int(host_ns) + (5e7))
        if len(window) < 2:
            return False
        joints = np.array([s.joints_deg for s in window], dtype=np.float64)
        if float(np.max(np.ptp(joints, axis=0))) > joint_tol_deg:
            return False
        pos = np.array([[s.x_mm, s.y_mm, s.z_mm] for s in window], dtype=np.float64)
        if float(np.max(np.ptp(pos, axis=0))) > pose_tol_mm:
            return False
        rots = [rpy_deg_to_matrix(s.rx_deg, s.ry_deg, s.rz_deg) for s in window]
        for idx in range(1, len(rots)):
            if rotation_angle_deg(rots[0], rots[idx]) > pose_tol_deg:
                return False
        # 平移两两距离（比逐轴 ptp 更严格，避免方向抵消）
        for idx in range(1, len(window)):
            if pose_translation_distance_mm(tuple(pos[0]), tuple(pos[idx])) > pose_tol_mm:
                return False
        return True

    # ------------------------------------------------------------------
    @classmethod
    def from_session(cls, session_dir: str | Path, max_dt_ms: float = 30.0,
                     history_s: float | None = None) -> "Synchronizer":
        """从 session 的 raw CSV 离线重建。history_s=None 表示保留全部样本。"""
        states = load_session_states(session_dir)
        span_s = 8.0
        if states:
            span_s = max(1.0, (states[-1].host_ns - states[0].host_ns) / 1e9 + 1.0)
        sync = cls(max_dt_ms=max_dt_ms, history_s=span_s if history_s is None else history_s)
        sync.extend(states)
        return sync


# ---------------------------------------------------------------------------
# 二分查找（纯 Python list，避免额外依赖）
# ---------------------------------------------------------------------------
def _nearest_index(sorted_ns: Sequence[int], target: int) -> int:
    if not sorted_ns:
        raise ValueError("空序列")
    lo, hi = 0, len(sorted_ns) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_ns[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return 0
    if lo >= len(sorted_ns):
        return len(sorted_ns) - 1
    return lo if abs(sorted_ns[lo] - target) <= abs(sorted_ns[lo - 1] - target) else lo - 1


def _lower_bound(sorted_ns: Sequence[int], target: int) -> int:
    lo, hi = 0, len(sorted_ns)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_ns[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _upper_bound(sorted_ns: Sequence[int], target: int) -> int:
    lo, hi = 0, len(sorted_ns)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_ns[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo
