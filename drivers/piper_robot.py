#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PiPER 左臂只读驱动（hand-eye 标定用）。

严格只读：只调用 ``C_PiperInterface_V2.ConnectPort(piper_init=False)`` 与 ``Get*`` 读取
接口，**绝不**调用 ``EnablePiper / MotionCtrl_* / JointCtrl / MoveJ / MoveP / GripperCtrl``
等任何写入或运动指令。``piper_init=False`` 会跳过 SDK 默认的 3 条查询握手帧，
实测整个连接期间 ``can0`` 的 TX 帧增量为 0 —— 即本驱动**一帧都不发送**，反馈全部来自
机械臂 200 Hz 主动广播。

用法::

    from drivers.piper_robot import PiperRobot

    arm = PiperRobot(can="can0", poll_hz=200)   # 构造不连接
    arm.start()                                  # 连接 + 后台只读采样线程
    st = arm.state()                             # 最近一次样本 RobotState | None
    arm.stop()

    python3 -m drivers.piper_robot --check       # 打印 10 个样本、频率、FK 交叉校验

单位约定（SDK 原始量，见 CONTRACT.md）：
- 关节角 ``joint_state.joint_1..6``：0.001 ° → 转为 deg；
- 末端位姿 ``end_pose.X/Y/Z_axis``：0.001 mm → 转为 mm；
- 末端姿态 ``end_pose.RX/RY/RZ_axis``：0.001 ° → 转为 deg（SDK 原始 RPY，ZYX 欧拉，见 docs）；
- 夹爪 ``gripper_state.grippers_angle``：0.001 mm → 转为 mm。

注意：``end_pose`` 的 XYZ 与 Z/RX 与 RY/RZ 分别位于 0x2A2/0x2A3/0x2A4 三帧上，
SDK 侧为「最近值拼接」，因此同一样本内各分量最多相差约 1 个反馈周期（200Hz 约 5ms）。

机型说明（2026-11-26 实测确认）：现场两臂为 **PiPER X**，末端位姿反馈由固件按
piper_x 运动学计算，与 piper_x URDF 正解一致到亚毫米；而 ``piper_sdk.kinematics.piper_fk``
实现的是 **PiPER H** 的 DH 模型，用它反算会产生 RMS 43.7mm / 127° 的假偏差。
``--check`` 因此用 ``drivers/_piper_x_kin.py``（piper_x URDF 正解）做主校验。
"""
from __future__ import annotations

import argparse
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Iterable, Optional

from piper_sdk import C_PiperInterface_V2
from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics

_JOINT_ATTRS = tuple(f"joint_{i}" for i in range(1, 7))
_MM_SCALE = 1e-3          # 0.001 mm -> mm
_DEG_SCALE = 1e-3         # 0.001 °  -> °


@dataclass(frozen=True)
class RobotState:
    """单次只读采样快照（字段名严格按 CONTRACT.md 第 2 节）。"""

    host_ns: int                                  # 采样时 time.monotonic_ns()
    joints_deg: tuple[float, ...]                 # 6 个关节角，度
    x_mm: float
    y_mm: float
    z_mm: float
    rx_deg: float
    ry_deg: float
    rz_deg: float
    gripper_mm: Optional[float]                   # 无夹爪反馈时为 None
    ctrl_mode: int
    arm_status: int
    motion_status: int


# 正运动学与旋转工具见 drivers/_piper_x_kin.py（--check 使用，运行期采样不依赖它）


class PiperRobot:
    """PiPER 左臂只读采样驱动：后台线程按 poll_hz 轮询反馈，保留最近 10s 历史。"""

    def __init__(self, can: str = "can0", poll_hz: float = 200.0,
                 history_s: float = 10.0) -> None:
        if not isinstance(can, str) or not can:
            raise ValueError("can 必须是非空字符串，例如 'can0'")
        if not (1.0 <= poll_hz <= 1000.0):
            raise ValueError("poll_hz 需在 [1, 1000] 内")
        if history_s <= 0:
            raise ValueError("history_s 必须为正")
        self.can = can
        self.poll_hz = float(poll_hz)
        self._piper: Optional[C_PiperInterface_V2] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[RobotState] = None
        self._history: Deque[RobotState] = deque(maxlen=max(16, int(poll_hz * history_s)))
        self._error: Optional[BaseException] = None
        self._started = False

    # ---------------- 生命周期 ----------------
    def start(self) -> None:
        """连接 CAN 并启动后台只读采样线程；失败抛 RuntimeError。"""
        if self._started:
            return
        try:
            # 构造函数只打开 socketcan；ConnectPort(piper_init=False) 不执行 SDK 默认
            # 的查询握手（SearchAllMotorMaxAngleSpd/MaxAccLimit/FirmwareVersion），
            # 因此本驱动连接期间不发送任何 CAN 帧（实测 can0 TX 增量 = 0），
            # 仅被动接收机械臂自己的 200 Hz 主动反馈广播。
            self._piper = C_PiperInterface_V2(self.can)
            self._piper.ConnectPort(piper_init=False)
        except Exception as exc:  # noqa: BLE001 - 统一转成 RuntimeError 暴露给上层
            self._piper = None
            raise RuntimeError(f"连接 PiPER（{self.can}）失败: {exc}") from exc

        self._stop_evt.clear()
        self._error = None
        self._started = True
        self._thread = threading.Thread(
            target=self._sample_loop, name=f"piper-read-{self.can}", daemon=True)
        self._thread.start()

        # 等待首个样本，避免调用方拿到 None 后误判；超时视为连接异常
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if self._error is not None:
                self.stop()
                raise RuntimeError(f"PiPER 采样线程启动失败: {self._error}") from self._error
            with self._lock:
                if self._latest is not None:
                    return
            time.sleep(0.01)
        self.stop()
        raise RuntimeError(f"PiPER（{self.can}）3s 内未收到任何反馈帧")

    def stop(self) -> None:
        """停止采样线程并断开 CAN；幂等。"""
        self._stop_evt.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        piper, self._piper = self._piper, None
        if piper is not None:
            try:
                piper.DisconnectPort()
            except Exception:  # noqa: BLE001 - 断开失败不应阻塞退出
                pass
        self._started = False

    def __enter__(self) -> "PiperRobot":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ---------------- 采样线程 ----------------
    def _sample_loop(self) -> None:
        period = 1.0 / self.poll_hz
        t_next = time.perf_counter()
        piper = self._piper
        assert piper is not None
        try:
            while not self._stop_evt.is_set():
                t_next += period
                delay = t_next - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    t_next = time.perf_counter()  # 落后时重新对齐，不累积漂移
                state = self._read_once(piper)
                with self._lock:
                    self._latest = state
                    self._history.append(state)
        except BaseException as exc:  # noqa: BLE001 - 线程异常必须留存给 state()
            self._error = exc
            self._stop_evt.set()

    @staticmethod
    def _read_once(piper: C_PiperInterface_V2) -> RobotState:
        """读取一次全部反馈并组装 RobotState（只调用 Get* 接口）。"""
        host_ns = time.monotonic_ns()
        joint_msg = piper.GetArmJointMsgs()
        pose_msg = piper.GetArmEndPoseMsgs()
        status_msg = piper.GetArmStatus()
        js = joint_msg.joint_state
        ep = pose_msg.end_pose
        st = status_msg.arm_status

        gripper_mm: Optional[float] = None
        try:
            gripper_mm = float(piper.GetArmGripperMsgs().gripper_state.grippers_angle) * _MM_SCALE
        except Exception:  # noqa: BLE001 - 无夹爪时字段不存在，不视为错误
            gripper_mm = None

        return RobotState(
            host_ns=host_ns,
            joints_deg=tuple(float(getattr(js, name)) * _DEG_SCALE for name in _JOINT_ATTRS),
            x_mm=float(ep.X_axis) * _MM_SCALE,
            y_mm=float(ep.Y_axis) * _MM_SCALE,
            z_mm=float(ep.Z_axis) * _MM_SCALE,
            rx_deg=float(ep.RX_axis) * _DEG_SCALE,
            ry_deg=float(ep.RY_axis) * _DEG_SCALE,
            rz_deg=float(ep.RZ_axis) * _DEG_SCALE,
            gripper_mm=gripper_mm,
            ctrl_mode=int(st.ctrl_mode),
            arm_status=int(st.arm_status),
            motion_status=int(st.motion_status),
        )

    # ---------------- 查询接口 ----------------
    def _raise_if_error(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"PiPER 采样线程异常: {self._error}") from self._error

    def state(self) -> Optional[RobotState]:
        """最近一次样本；线程异常时抛 RuntimeError。"""
        self._raise_if_error()
        with self._lock:
            return self._latest

    def latest(self) -> Optional[RobotState]:
        """同 state()。"""
        return self.state()

    def samples_since(self, host_ns: int) -> list[RobotState]:
        """返回 host_ns >= 给定时间戳的样本（升序），用于时间窗同步/静止判定。"""
        self._raise_if_error()
        with self._lock:
            return [s for s in self._history if s.host_ns >= host_ns]

    def fps_estimate(self, window_s: float = 1.0) -> float:
        """依据最近 window_s 内样本的 host_ns 估计实际采样频率。"""
        self._raise_if_error()
        now_ns = time.monotonic_ns()
        with self._lock:
            recent = [s.host_ns for s in self._history if now_ns - s.host_ns <= window_s * 1e9]
        if len(recent) < 2 or recent[-1] <= recent[0]:
            return 0.0
        return (len(recent) - 1) / ((recent[-1] - recent[0]) * 1e-9)

    def is_steady(self, window_s: float = 0.3, joint_tol_deg: float = 0.15,
                  pose_tol_mm: float = 0.5, pose_tol_deg: float = 0.2) -> bool:
        """最近 window_s 内关节角与末端位姿是否都在容差内静止。

        判定基于窗口内各量的**峰峰值**（max-min），对单个偶发跳变更稳健，
        同时比标准差更能约束「都在容差内」的语义。
        """
        self._raise_if_error()
        if window_s <= 0:
            raise ValueError("window_s 必须为正")
        now_ns = time.monotonic_ns()
        with self._lock:
            window = [s for s in self._history if now_ns - s.host_ns <= window_s * 1e9]
        if len(window) < 2:
            return False
        for idx in range(6):
            vals = [s.joints_deg[idx] for s in window]
            if max(vals) - min(vals) > joint_tol_deg:
                return False
        for axis in ("x_mm", "y_mm", "z_mm"):
            vals = [getattr(s, axis) for s in window]
            if max(vals) - min(vals) > pose_tol_mm:
                return False
        for axis in ("rx_deg", "ry_deg", "rz_deg"):
            vals = [getattr(s, axis) for s in window]
            if max(vals) - min(vals) > pose_tol_deg:
                return False
        return True


# --------------------------------------------------------------------------- #
# --check CLI
# --------------------------------------------------------------------------- #
def _fk_cross_check(states: Iterable[RobotState], dh_is_offset: int = 0x01) -> dict[str, Any]:
    """FK 交叉校验：piper_x URDF 正解 vs 位姿反馈（主），SDK piper_fk(piper_h) vs 反馈（参考）。"""
    from drivers._piper_x_kin import piper_x_fk, pose_errors  # 延迟导入，采样路径不需要

    sdk_fk = C_PiperForwardKinematics(dh_is_offset=dh_is_offset)

    def _sdk(q: Iterable[float]) -> tuple[float, ...]:
        out = sdk_fk.CalFK([math.radians(v) for v in q])[5]
        return (out[0], out[1], out[2], out[3], out[4], out[5])

    return {
        "piper_x": pose_errors(states, piper_x_fk),
        "sdk_piper_h": pose_errors(states, _sdk),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PiPER 左臂只读驱动自检（不下发任何运动/使能指令）")
    ap.add_argument("--check", action="store_true",
                    help="连接后打印 10 个样本、实际频率与 FK 交叉校验结果")
    ap.add_argument("--can", default="can0", help="CAN 接口名，左臂默认 can0")
    ap.add_argument("--poll-hz", type=float, default=200.0, help="采样频率")
    ap.add_argument("--frames", type=int, default=10, help="--check 打印的样本个数")
    ap.add_argument("--dh-is-offset", type=lambda s: int(s, 0), default=0x01,
                    help="piper_fk 的关节 2/3 偏移约定，0x01=有 2° 偏移（SDK 默认）")
    args = ap.parse_args(argv)
    if not args.check:
        ap.print_help()
        print("\n[提示] 本模块为库 + 自检入口；请使用 `python3 -m drivers.piper_robot --check`。")
        return 2

    print("=" * 92)
    print(f"PiPER 只读驱动自检：CAN={args.can}  poll_hz={args.poll_hz:g}  "
          f"（左臂=can0，右臂=can1 本项目不接入）")
    print("=" * 92)
    robot = PiperRobot(can=args.can, poll_hz=args.poll_hz)
    try:
        robot.start()
        print(f"[连接] CAN 名 = {robot.can}；已启动后台只读采样线程")
        time.sleep(0.6)  # 让历史缓冲填一些样本，便于频率估计
        fps = robot.fps_estimate(window_s=0.5)
        print(f"[频率] fps_estimate = {fps:.2f} Hz（目标 {args.poll_hz:g} Hz）")

        n = max(1, args.frames)
        interval = 1.0 / args.poll_hz
        samples: list[RobotState] = []
        for _ in range(n):
            time.sleep(interval)
            st = robot.state()
            if st is not None:
                samples.append(st)
        if not samples:
            print("[错误] 未收到任何样本")
            return 1

        print(f"\n[样本] 连续打印 {len(samples)} 个样本：")
        print(f"{'#':>2} {'host_ns':>16} {'j1..j6 (deg)':>44} "
              f"{'xyz (mm)':>28} {'rpy (deg)':>34} {'grip':>7} "
              f"{'ctrl/arm/mot':>13}")
        for i, st in enumerate(samples):
            j = " ".join(f"{v:7.3f}" for v in st.joints_deg)
            xyz = " ".join(f"{v:8.3f}" for v in (st.x_mm, st.y_mm, st.z_mm))
            rpy = " ".join(f"{v:9.3f}" for v in (st.rx_deg, st.ry_deg, st.rz_deg))
            grip = "None" if st.gripper_mm is None else f"{st.gripper_mm:.3f}"
            print(f"{i:>2} {st.host_ns:>16} {j:>44} {xyz:>28} {rpy:>34} {grip:>7} "
                  f"{st.ctrl_mode}/{st.arm_status}/{st.motion_status}")

        last = samples[-1]
        print(f"\n[状态] ctrl_mode={last.ctrl_mode} arm_status={last.arm_status} "
              f"motion_status={last.motion_status} gripper_mm={last.gripper_mm}")
        print(f"[静止] is_steady(0.3s) = {robot.is_steady()}")

        print("\n[FK 交叉校验] 正运动学(关节角) vs 位姿反馈")
        res = _fk_cross_check(samples, dh_is_offset=args.dh_is_offset)
        for name, r in (("piper_x URDF（本次实测机型）", res["piper_x"]),
                        ("piper_sdk piper_h DH（SDK 自带，机型不符）", res["sdk_piper_h"])):
            print(f"  [{name}]")
            print(f"    平移误差均值: dx={r['mean_dx_mm']:+.3f} mm  dy={r['mean_dy_mm']:+.3f} mm  "
                  f"dz={r['mean_dz_mm']:+.3f} mm  RMS={r['rms_mm']:.3f} mm")
            print(f"    旋转测地角: 均值 {r['mean_rot_deg']:.3f} deg, 最大 {r['max_rot_deg']:.3f} deg")
        px = res["piper_x"]
        if px["rms_mm"] <= 2.0 and px["mean_rot_deg"] <= 2.0:
            print("  [OK] piper_x 正解与位姿反馈一致（亚毫米级），位姿反馈可直接用于标定；")
            print("       SDK 自带 piper_fk 是 piper_h 模型，不要用于本机型（会得到 ~44mm/127° 假偏差）。")
        else:
            print("  [WARNING] 连 piper_x 正解也与反馈不一致，需现场复核机型/固件。")
        print("=" * 92)
    finally:
        robot.stop()
        print("[断开] 已停止采样并断开 CAN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
