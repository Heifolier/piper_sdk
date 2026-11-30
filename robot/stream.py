#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""状态采样 / 运动指令流 / 到位等待（``robot/control.py`` 的内部支撑模块）。

拆成独立文件是为了遵守「单文件 <500 行」：``control.py`` 只保留对外的
:class:`PiperCommander` 命令接口，本模块负责三个线程相关细节：

1. :class:`Sampler`：200Hz 只读采样线程（仅调用 ``Get*``，不发帧）；
2. :class:`MotionStream`：按固定频率发送 ``MotionCtrl_2`` 心跳 + 目标帧的指令流；
3. :func:`wait_pose` / :func:`wait_joints` / :func:`wait_gripper`：阻塞式到位判定，
   期间持续做状态就绪、反馈新鲜、异常状态与卡死检查。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from piper_sdk import C_PiperInterface_V2

from robot.ik import Pose, pose_delta
from robot.safety import MotionSafetyError, MotionTimeout, SafetyLimits

_MM_SCALE = 1e-3   # 0.001 mm -> mm
_DEG_SCALE = 1e-3  # 0.001 deg -> deg

_ERR_FLAGS = (
    "joint_1_angle_limit", "joint_2_angle_limit", "joint_3_angle_limit",
    "joint_4_angle_limit", "joint_5_angle_limit", "joint_6_angle_limit",
    "communication_status_joint_1", "communication_status_joint_2",
    "communication_status_joint_3", "communication_status_joint_4",
    "communication_status_joint_5", "communication_status_joint_6",
)

MODE_NAMES = {0x00: "待机(0x00)", 0x01: "CAN控制(0x01)", 0x02: "示教(0x02)",
              0x03: "以太网(0x03)", 0x04: "WiFi(0x04)", 0x07: "离线轨迹(0x07)"}
ARM_STATUS_NAMES = {0x00: "NORMAL", 0x01: "急停", 0x02: "无解", 0x03: "奇异点",
                    0x04: "目标角超限", 0x05: "关节通信异常", 0x06: "关节抱闸未打开",
                    0x07: "碰撞", 0x08: "拖动示教超速", 0x09: "关节状态异常",
                    0x0A: "其他异常", 0x0B: "示教记录", 0x0C: "示教执行",
                    0x0D: "示教暂停", 0x0E: "主控NTC过温", 0x0F: "泄放电阻过温"}


@dataclass(frozen=True)
class ArmState:
    """一次只读状态快照（物理单位：mm / deg）。"""

    host_ns: int
    joints_deg: tuple[float, ...]
    x_mm: float
    y_mm: float
    z_mm: float
    rx_deg: float
    ry_deg: float
    rz_deg: float
    gripper_mm: Optional[float]
    ctrl_mode: int
    arm_status: int
    motion_status: int
    mode_feed: int
    teach_status: int
    enabled: bool
    err_flags: tuple[str, ...] = ()
    gripper_effort: Optional[int] = None   # 0.001 N·m（正负号随 SDK 原始值）

    def pose(self) -> Pose:
        """末端位姿 (x,y,z,rx,ry,rz)。"""
        return (self.x_mm, self.y_mm, self.z_mm,
                self.rx_deg, self.ry_deg, self.rz_deg)


class Sampler:
    """只读采样线程：仅调用 ``Get*`` 接口，一帧都不发送。"""

    def __init__(self, piper: C_PiperInterface_V2, poll_hz: float = 200.0) -> None:
        self._piper = piper
        self._period = 1.0 / max(1.0, poll_hz)
        self._state: Optional[ArmState] = None
        self._error: Optional[BaseException] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop.clear()
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="piper-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    @property
    def error(self) -> Optional[BaseException]:
        return self._error

    def read(self) -> Optional[ArmState]:
        """最近一次状态（不抛异常，供等待逻辑内部重试）。"""
        with self._lock:
            return self._state

    def _loop(self) -> None:
        next_t = time.perf_counter()
        try:
            while not self._stop.is_set():
                next_t += self._period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()
                state = self._read_once()
                with self._lock:
                    self._state = state
        except BaseException as exc:  # noqa: BLE001 - 线程异常留给上层
            self._error = exc
            self._stop.set()

    def _read_once(self) -> ArmState:
        piper = self._piper
        host_ns = time.monotonic_ns()
        joint_msg = piper.GetArmJointMsgs()
        pose_msg = piper.GetArmEndPoseMsgs()
        status = piper.GetArmStatus().arm_status
        js, ep = joint_msg.joint_state, pose_msg.end_pose
        gripper_mm: Optional[float] = None
        gripper_effort: Optional[int] = None
        try:
            gs = piper.GetArmGripperMsgs().gripper_state
            gripper_mm = float(gs.grippers_angle) * _MM_SCALE
            gripper_effort = int(gs.grippers_effort)
        except Exception:  # noqa: BLE001
            pass
        try:
            enabled = bool(all(piper.GetArmEnableStatus()))
        except Exception:  # noqa: BLE001
            enabled = False
        err = status.err_status
        return ArmState(
            host_ns=host_ns,
            joints_deg=tuple(float(getattr(js, f"joint_{i}")) * _DEG_SCALE for i in range(1, 7)),
            x_mm=float(ep.X_axis) * _MM_SCALE,
            y_mm=float(ep.Y_axis) * _MM_SCALE,
            z_mm=float(ep.Z_axis) * _MM_SCALE,
            rx_deg=float(ep.RX_axis) * _DEG_SCALE,
            ry_deg=float(ep.RY_axis) * _DEG_SCALE,
            rz_deg=float(ep.RZ_axis) * _DEG_SCALE,
            gripper_mm=gripper_mm,
            ctrl_mode=int(status.ctrl_mode),
            arm_status=int(status.arm_status),
            motion_status=int(status.motion_status),
            mode_feed=int(status.mode_feed),
            teach_status=int(status.teach_status),
            enabled=enabled,
            err_flags=tuple(n for n in _ERR_FLAGS if bool(getattr(err, n))),
            gripper_effort=gripper_effort,
        )


def require_state(sampler: Sampler) -> ArmState:
    """取最新状态；采样线程异常/无状态时抛 :class:`MotionSafetyError`。"""
    if sampler.error is not None:
        raise MotionSafetyError(f"状态采样线程异常: {sampler.error}") from sampler.error
    state = sampler.read()
    if state is None:
        raise MotionSafetyError("没有机械臂状态反馈，禁止发送运动指令")
    return state


class MotionStream:
    """运动指令流线程：固定周期发送 MotionCtrl_2 心跳 + EndPoseCtrl/JointCtrl/GripperCtrl。"""

    def __init__(self, *, send_motionctrl: Callable[[int, int, int], None],
                 send_endpose: Callable[[Sequence[float]], None],
                 send_jointctrl: Callable[[Sequence[float]], None],
                 send_gripper: Callable[[float, int, int], None],
                 send_hz: float, gripper_hz: float, heartbeat_s: float) -> None:
        self._send_motionctrl = send_motionctrl
        self._send_endpose = send_endpose
        self._send_jointctrl = send_jointctrl
        self._send_gripper = send_gripper
        self._send_hz = send_hz
        self._gripper_hz = gripper_hz
        self._heartbeat_s = heartbeat_s
        self._stop = threading.Event()
        self._error: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, kind: str, target: Any, move_mode: int, speed: int,
              effort: int = 0) -> None:
        self.stop()
        self._error = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop,
                                        args=(kind, target, move_mode, speed, effort),
                                        name=f"piper-stream-{kind}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def check(self) -> None:
        """指令流线程若已异常退出，抛出以便上层立即回待机。"""
        if self._error is not None:
            raise MotionSafetyError(f"运动指令流异常: {self._error}") from self._error

    def _loop(self, kind: str, target: Any, move_mode: int, speed: int, effort: int) -> None:
        hz = self._gripper_hz if kind == "gripper" else self._send_hz
        interval = 1.0 / hz
        next_t = time.perf_counter()
        last_hb = -1e9
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if kind != "gripper" and now - last_hb >= self._heartbeat_s:
                    self._send_motionctrl(0x01, move_mode, speed)  # CAN 控制模式心跳
                    last_hb = now
                if kind == "pose":
                    self._send_endpose(target)
                elif kind == "joint":
                    self._send_jointctrl(target)
                elif kind == "gripper":
                    self._send_gripper(float(target), effort, 0x01)
                next_t += interval
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            self._stop.set()


def _poll(sampler: Sampler, safety: SafetyLimits, stream: MotionStream) -> ArmState:
    """一次采样 + 指令流异常 + 状态就绪检查。"""
    stream.check()
    state = require_state(sampler)
    safety.check_state_ready(state, time.monotonic_ns(),
                             require_can_mode=False, require_enabled=True)
    return state


def wait_pose(sampler: Sampler, safety: SafetyLimits, stream: MotionStream,
              target: Pose, timeout_s: float) -> dict[str, Any]:
    """等待末端位姿进入阈值并保持 ``safety.settle_s``。超时抛 :class:`MotionTimeout`。"""
    t0 = time.monotonic()
    ok_since: Optional[float] = None
    last_pose: Optional[Pose] = None
    last_move_ns = time.monotonic_ns()
    while True:
        now = time.monotonic()
        if now - t0 > timeout_s:
            raise MotionTimeout(f"等待到位超时（{timeout_s}s）")
        state = _poll(sampler, safety, stream)
        dp, dr = pose_delta(state.pose(), target)
        if dp <= safety.tol_pos_mm and dr <= safety.tol_rot_deg:
            if ok_since is None:
                ok_since = now
            elif now - ok_since >= safety.settle_s:
                return {"pose": list(state.pose()), "joints_deg": list(state.joints_deg),
                        "error_mm": dp, "error_deg": dr, "elapsed_s": now - t0}
        else:
            ok_since = None
            # 卡死检测：固件报「已到位」+ 1.5s 内位姿几乎不变 + 误差仍大 → 异常
            if last_pose is None or pose_delta(last_pose, state.pose())[0] > 0.2:
                last_pose = state.pose()
                last_move_ns = time.monotonic_ns()
            elif (state.motion_status == 0x00
                  and (time.monotonic_ns() - last_move_ns) * 1e-9 > 1.5
                  and dp > 2.0 * safety.tol_pos_mm):
                raise MotionSafetyError(
                    f"固件报到位但位姿 1.5s 未再变化且误差 {dp:.2f}mm/{dr:.2f}° 未收敛")
        time.sleep(0.02)


def wait_joints(sampler: Sampler, safety: SafetyLimits, stream: MotionStream,
                target: Sequence[float], timeout_s: float) -> dict[str, Any]:
    """等待关节角进入阈值。超时抛 :class:`MotionTimeout`。"""
    t0 = time.monotonic()
    ok_since: Optional[float] = None
    while True:
        now = time.monotonic()
        if now - t0 > timeout_s:
            raise MotionTimeout(f"等待关节到位超时（{timeout_s}s）")
        state = _poll(sampler, safety, stream)
        errs = [abs(a - b) for a, b in zip(state.joints_deg, target)]
        if max(errs) <= safety.tol_joint_deg:
            if ok_since is None:
                ok_since = now
            elif now - ok_since >= safety.settle_s:
                return {"joints_deg": list(state.joints_deg), "pose": list(state.pose()),
                        "max_joint_error_deg": max(errs), "elapsed_s": now - t0}
        else:
            ok_since = None
        time.sleep(0.02)


def wait_gripper(sampler: Sampler, safety: SafetyLimits, stream: MotionStream,
                 target_mm: float, timeout_s: float) -> dict[str, Any]:
    """等待夹爪开口进入阈值。超时抛 :class:`MotionTimeout`。"""
    t0 = time.monotonic()
    ok_since: Optional[float] = None
    while True:
        now = time.monotonic()
        if now - t0 > timeout_s:
            raise MotionTimeout(f"等待夹爪到位超时（{timeout_s}s）")
        state = _poll(sampler, safety, stream)
        if state.gripper_mm is None:
            raise MotionSafetyError("夹爪无反馈，无法确认开合")
        err = abs(state.gripper_mm - target_mm)
        if err <= safety.tol_gripper_mm:
            if ok_since is None:
                ok_since = now
            elif now - ok_since >= safety.gripper.settle_s:
                return {"gripper_mm": state.gripper_mm, "error_mm": err,
                        "elapsed_s": now - t0}
        else:
            ok_since = None
        time.sleep(0.02)


class TrajectoryStream:
    """连续轨迹流：每个控制周期用回调算当前目标并发送，**不在段间停流**。

    与 :class:`MotionStream` 的区别：``MotionStream`` 发送固定目标；本类通过
    ``target_fn(t)`` 随时间给出新目标，返回 ``None`` 表示轨迹结束。这样固件看到的
    是一串连续的 100Hz 目标，配合五次多项式速度曲线即可做到无停顿的平滑运动；
    上层仍可在任意时刻 ``stop()`` / 触发 :meth:`check` 抛错来中止。
    """

    def __init__(self, *, send_motionctrl: Callable[[int, int, int], None],
                 send_endpose: Callable[[Sequence[float]], None],
                 send_hz: float, heartbeat_s: float) -> None:
        self._send_motionctrl = send_motionctrl
        self._send_endpose = send_endpose
        self._send_hz = float(send_hz)
        self._heartbeat_s = float(heartbeat_s)
        self._stop = threading.Event()
        self._done = threading.Event()
        self._error: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None
        self._target: Optional[tuple[float, ...]] = None

    @property
    def target(self) -> Optional[tuple[float, ...]]:
        """最近一次下发的目标位姿（供上层算跟随偏差）。"""
        return self._target

    def start(self, target_fn: Callable[[float], Optional[Sequence[float]]],
              move_mode: int, speed: int) -> None:
        self.stop()
        self._error = None
        self._target = None
        self._done.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop,
                                        args=(target_fn, move_mode, speed),
                                        name="piper-trajectory", daemon=True)
        self._thread.start()

    def _loop(self, target_fn: Callable[[float], Optional[Sequence[float]]],
              move_mode: int, speed: int) -> None:
        interval = 1.0 / max(1.0, self._send_hz)
        t0 = time.monotonic()
        next_t = time.perf_counter()
        last_hb = -1e9
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                target = target_fn(now - t0)
                if target is None:
                    self._done.set()
                    return
                if now - last_hb >= self._heartbeat_s:
                    self._send_motionctrl(0x01, move_mode, speed)  # CAN 控制模式心跳
                    last_hb = now
                self._target = tuple(float(v) for v in target)
                self._send_endpose(self._target)
                next_t += interval
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            self._done.set()

    def check(self) -> None:
        """轨迹线程异常则抛出（与 ``MotionStream.check`` 同签名，便于复用等待函数）。"""
        if self._error is not None:
            raise MotionSafetyError(f"轨迹流异常: {self._error}") from self._error

    def is_done(self) -> bool:
        return self._done.is_set()

    def wait_done(self, timeout_s: float) -> bool:
        return self._done.wait(timeout_s)

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._done.set()
