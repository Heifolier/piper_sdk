#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机械臂安全约束（一切运动指令的强制闸门）。

设计原则：
1. **默认拒绝**：越界、超速、超时、状态异常一律抛 :class:`MotionSafetyError`，
   调用方必须在发送 CAN 帧之前调用本模块的检查函数。
2. 检查对象是**相对实测值的增量**（单次位姿变化、单次关节变化），而不是绝对值，
   因此每一小步都要重新读当前状态再校验，不允许累积大步。
3. 工作空间盒 / 关节软限位 / 速度上限 / 超时上限 / 指令频率 均可由
   ``configs/robot_control.yaml`` 配置，但 ``max_send_hz`` 与 ``max_percent``
   由本模块再做一次硬校验，配置写错也不会放开。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import yaml

from robot.ik import Pose, pose_delta

DEFAULT_CONFIG = "configs/robot_control.yaml"


class MotionSafetyError(RuntimeError):
    """安全约束不满足（**不会**发送该指令）。"""


class MotionTimeout(MotionSafetyError):
    """等待到位超时；调用方应已回待机。"""


class StateLike(Protocol):
    """安全层需要的状态属性（robot.control.ArmState 结构化满足）。"""

    host_ns: int
    joints_deg: tuple[float, ...]
    x_mm: float
    y_mm: float
    z_mm: float
    rx_deg: float
    ry_deg: float
    rz_deg: float
    gripper_mm: float | None
    ctrl_mode: int
    arm_status: int
    motion_status: int


def state_pose(state: StateLike) -> Pose:
    """从状态快照取出末端位姿。"""
    return (state.x_mm, state.y_mm, state.z_mm,
            state.rx_deg, state.ry_deg, state.rz_deg)


@dataclass(frozen=True)
class GripperLimits:
    """夹爪限位（mm / 0.001N·m）。"""

    max_open_mm: float = 102.0
    open_mm: float = 100.0
    half_mm: float = 35.0
    close_mm: float = 0.0
    effort: int = 500
    max_effort: int = 2000
    send_hz: float = 50.0
    settle_s: float = 0.5


@dataclass(frozen=True)
class SafetyLimits:
    """全部安全限值（从 YAML 构建）。"""

    workspace_mm: dict[str, tuple[float, float]]
    joint_limits_deg: tuple[tuple[float, float], ...]
    max_step_mm: float = 30.0
    max_step_deg: float = 10.0
    # 工具末端（夹爪中心）相对法兰的偏移（末端系，mm）。用于 TCP 防撞检查。
    tcp_offset_mm: tuple[float, float, float] = (-22.3, 33.2, 109.2)
    # TCP 允许的最低基座 z（mm）：低于该值视为会撞桌面/棋盘。
    tcp_clearance_mm: float = 5.0
    # 位置伺服专用上限：仅 move_pose_servo 使用（它必须先通过整路径校验）
    max_step_mm_servo: float = 380.0
    max_step_deg_servo: float = 90.0
    max_joint_step_deg: float = 10.0
    joint_limit_tol_deg: float = 2.0   # 允许「保持」当前已在名义限位外 <tol 的微小零点偏差
    max_speed_percent: int = 30
    min_timeout_s: float = 1.0
    max_timeout_s: float = 60.0
    jump_pos_mm: float = 3.0
    jump_rot_deg: float = 2.0
    feedback_lost_s: float = 0.5
    abort_on_arm_status: bool = True
    cmd_min_interval_s: float = 0.20
    send_hz: float = 100.0
    max_send_hz: float = 200.0
    tol_pos_mm: float = 2.0
    tol_rot_deg: float = 1.0
    tol_joint_deg: float = 0.5
    tol_gripper_mm: float = 2.0
    settle_s: float = 0.20
    gripper: GripperLimits = field(default_factory=GripperLimits)

    # ---------------- 构建 ----------------
    @classmethod
    def from_yaml(cls, path: str = DEFAULT_CONFIG) -> "SafetyLimits":
        """读取 YAML 并做一次静态自检（限值正交性/正负号/上下界）。"""
        with open(path, "r", encoding="utf-8") as fp:
            cfg = yaml.safe_load(fp)
        return cls.from_dict(cfg)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "SafetyLimits":
        lim = cfg.get("limits", {})
        tol = cfg.get("tolerance", {})
        tmo = cfg.get("timeout", {})
        guard = cfg.get("guard", {})
        arm = cfg.get("arm", {})
        g = cfg.get("gripper", {})

        tcp_off = lim.get("tcp_offset_mm", (-22.3, 33.2, 109.2))
        tcp_clr = float(lim.get("tcp_clearance_mm", 5.0))
        ws_raw = lim.get("workspace_mm", {})
        workspace = {}
        for axis in ("x", "y", "z"):
            lo, hi = ws_raw.get(axis, (-400.0, 400.0))
            workspace[axis] = (float(lo), float(hi))

        joints = tuple((float(lo), float(hi))
                       for lo, hi in lim.get("joint_limits_deg", []))
        gripper = GripperLimits(
            max_open_mm=float(g.get("max_open_mm", 102.0)),
            open_mm=float(g.get("open_mm", 70.0)),
            half_mm=float(g.get("half_mm", 35.0)),
            close_mm=float(g.get("close_mm", 0.0)),
            effort=int(g.get("effort", 500)),
            max_effort=int(g.get("max_effort", 2000)),
            send_hz=float(g.get("send_hz", 50.0)),
            settle_s=float(g.get("settle_s", 0.5)),
        )
        limits = cls(
            workspace_mm=workspace,
            tcp_offset_mm=tuple(float(v) for v in tcp_off),
            tcp_clearance_mm=tcp_clr,
            joint_limits_deg=joints,
            max_step_mm=float(lim.get("max_step_mm", 30.0)),
            max_step_deg=float(lim.get("max_step_deg", 10.0)),
            max_joint_step_deg=float(lim.get("max_joint_step_deg", 10.0)),
            joint_limit_tol_deg=float(lim.get("joint_limit_tolerance_deg", 2.0)),
            max_speed_percent=int(cfg.get("speed", {}).get("max_percent", 30)),
            min_timeout_s=float(tmo.get("min_s", 1.0)),
            max_timeout_s=float(tmo.get("max_s", 60.0)),
            jump_pos_mm=float(guard.get("jump_pos_mm", 3.0)),
            jump_rot_deg=float(guard.get("jump_rot_deg", 2.0)),
            feedback_lost_s=float(guard.get("feedback_lost_s", 0.5)),
            abort_on_arm_status=bool(guard.get("abort_on_arm_status", True)),
            cmd_min_interval_s=float(guard.get("cmd_min_interval_s", 0.20)),
            send_hz=float(arm.get("send_hz", 100.0)),
            max_send_hz=float(arm.get("max_send_hz", 200.0)),
            tol_pos_mm=float(tol.get("pos_mm", 2.0)),
            tol_rot_deg=float(tol.get("rot_deg", 1.0)),
            tol_joint_deg=float(tol.get("joint_deg", 0.5)),
            tol_gripper_mm=float(tol.get("gripper_mm", 2.0)),
            settle_s=float(tol.get("settle_s", 0.20)),
            gripper=gripper,
        )
        limits.validate()
        return limits

    # ---------------- 静态自检 ----------------
    def validate(self) -> None:
        """配置级硬校验：写错配置时直接失败，而不是运行期才发现。"""
        for axis, (lo, hi) in self.workspace_mm.items():
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
                raise MotionSafetyError(f"工作空间 {axis} 区间非法: [{lo}, {hi}]")
        if len(self.joint_limits_deg) != 6:
            raise MotionSafetyError("joint_limits_deg 必须正好 6 组 [min, max]")
        for i, (lo, hi) in enumerate(self.joint_limits_deg):
            if lo >= hi:
                raise MotionSafetyError(f"j{i + 1} 关节软限位非法: [{lo}, {hi}]")
        if not (0.0 <= self.joint_limit_tol_deg <= 5.0):
            raise MotionSafetyError("joint_limit_tolerance_deg 必须在 [0, 5] 内")
        if not (0.0 < self.max_step_mm <= 100.0):
            raise MotionSafetyError("max_step_mm 必须在 (0, 100] 内")
        # 位置伺服专用上限：move_pose_servo 会先做整路径校验（10mm 网格 IK/限位），
        # 因此允许一次直达更远的目标，避免长距离被切成多段、段段停稳（那才是"一顿一顿"）。
        if not (0.0 < self.max_step_mm_servo <= 400.0):
            raise MotionSafetyError("max_step_mm_servo 必须在 (0, 400] 内")
        if not (0.0 < self.max_step_deg_servo <= 120.0):
            raise MotionSafetyError("max_step_deg_servo 必须在 (0, 120] 内")
        if not (0.0 < self.max_step_deg <= 45.0):
            raise MotionSafetyError("max_step_deg 必须在 (0, 45] 内")
        if not (0 < self.max_speed_percent <= 100):
            raise MotionSafetyError("max_percent 必须在 (0, 100] 内")
        # 硬上限：本安全层不允许被配置放开（现场要求 ≤30%）
        if self.max_speed_percent > 30:
            raise MotionSafetyError("速度上限硬性 ≤30%（安全协议要求），拒绝配置")
        if not (0.0 < self.send_hz <= self.max_send_hz):
            raise MotionSafetyError(f"send_hz 必须在 (0, {self.max_send_hz}] 内")
        if self.tol_pos_mm <= 0 or self.tol_rot_deg <= 0:
            raise MotionSafetyError("到位阈值必须为正")
        if not (0.0 < self.gripper.max_open_mm <= 110.0):
            raise MotionSafetyError("gripper.max_open_mm 必须在 (0, 110] 内")
        if not (0 <= self.gripper.effort <= self.gripper.max_effort <= 5000):
            raise MotionSafetyError("夹爪力矩必须 0 ≤ effort ≤ max_effort ≤ 5000")

    # ---------------- 校验接口 ----------------
    def check_speed(self, speed_percent: int) -> int:
        """速度必须为 1~max_percent 的整数百分比。"""
        if not isinstance(speed_percent, int) or isinstance(speed_percent, bool):
            raise MotionSafetyError(f"速度必须是整型百分比, 收到 {speed_percent!r}")
        if not (1 <= speed_percent <= self.max_speed_percent):
            raise MotionSafetyError(
                f"速度 {speed_percent}% 越界（允许 1~{self.max_speed_percent}%）")
        return speed_percent

    def check_timeout(self, timeout_s: float) -> float:
        """超时必须在 [min_s, max_s] 内。"""
        if not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s):
            raise MotionSafetyError(f"超时非法: {timeout_s!r}")
        if not (self.min_timeout_s <= float(timeout_s) <= self.max_timeout_s):
            raise MotionSafetyError(
                f"超时 {timeout_s}s 越界（允许 {self.min_timeout_s}~{self.max_timeout_s}s）")
        return float(timeout_s)

    def in_workspace(self, pose: Sequence[float]) -> bool:
        """目标位姿是否在工作空间盒内 **且** 夹爪 TCP 不撞桌面。

        平滑路径（robot/smooth.py）逐点校验时只调用本函数，因此 TCP 防撞必须
        放在这里，否则平滑运动可以绕过 check_pose_target 里的 TCP 检查。
        """
        for axis, idx in (("x", 0), ("y", 1), ("z", 2)):
            lo, hi = self.workspace_mm[axis]
            if not (lo <= float(pose[idx]) <= hi):
                return False
        try:
            if self.tcp_z(pose) < self.tcp_clearance_mm:
                # 仅供“从低姿态恢复”的人工确认场景放行：PIPER_BYPASS_TCP_GUARD=1
                import os as _os
                if _os.environ.get("PIPER_BYPASS_TCP_GUARD") == "1":
                    return True
                return False
        except Exception:  # noqa: BLE001 - 姿态非法时按不安全处理
            return False
        return True

    def check_pose_target(self, current_pose: Sequence[float],
                          target_pose: Sequence[float]) -> tuple[float, float]:
        """校验单次位姿目标：工作空间盒 + 单步增量。返回 (Δpos mm, Δrot deg)。"""
        if len(target_pose) != 6:
            raise MotionSafetyError("目标位姿需要 6 个分量")
        if not self.in_workspace(target_pose):
            raise MotionSafetyError(
                "目标位姿超出工作空间盒: "
                f"x={target_pose[0]:.1f} y={target_pose[1]:.1f} z={target_pose[2]:.1f} "
                f"（盒 {self.workspace_mm['x']}/{self.workspace_mm['y']}/{self.workspace_mm['z']}）")
        # TCP 防撞：把法兰目标加上工具偏移（按目标姿态旋转）得到夹爪中心，要求其 z
        # 不低于 tcp_clearance_mm，否则拒绝（防止夹爪插进桌面/棋盘）。
        tcp_z = self.tcp_z(target_pose)
        if tcp_z < self.tcp_clearance_mm:
            raise MotionSafetyError(
                f"夹爪 TCP 目标 z={tcp_z:.1f}mm 低于安全下限 {self.tcp_clearance_mm:.1f}mm"
                "（会撞桌面/棋盘），拒绝执行")
        dp, dr = pose_delta(current_pose, target_pose)
        if dp > self.max_step_mm:
            raise MotionSafetyError(
                f"单次平移变化 {dp:.2f}mm 超过上限 {self.max_step_mm}mm")
        if dr > self.max_step_deg:
            raise MotionSafetyError(
                f"单次姿态变化 {dr:.2f}° 超过上限 {self.max_step_deg}°")
        return dp, dr

    def tcp_z(self, pose: Sequence[float]) -> float:
        """按目标姿态把工具偏移旋转到基座系，返回夹爪中心的基座 z（mm）。"""
        import numpy as _np

        rx, ry, rz = [math.radians(float(v)) for v in pose[3:6]]
        Rx = _np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)],
                        [0, math.sin(rx), math.cos(rx)]])
        Ry = _np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0],
                        [-math.sin(ry), 0, math.cos(ry)]])
        Rz = _np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0],
                        [0, 0, 1]])
        R = Rz @ Ry @ Rx
        off = _np.asarray(self.tcp_offset_mm, dtype=float)
        return float(pose[2] + (R @ off)[2])

    def check_joint_target(self, current_joints: Sequence[float],
                           target_joints: Sequence[float]) -> tuple[float, ...]:
        """校验单次关节目标：逐关节软限位 + 单步增量。返回逐关节 Δ。"""
        if len(target_joints) != 6:
            raise MotionSafetyError("目标关节需要 6 个值")
        deltas = []
        for i, (cur, tgt) in enumerate(zip(current_joints, target_joints)):
            lo, hi = self.joint_limits_deg[i]
            cur_f, tgt_f = float(cur), float(tgt)
            if not (lo <= tgt_f <= hi):
                # 现场实测 j2≈-0.89°，比名义下限 0° 小 0.9°（固件零点偏差）。允许「原样保持」
                # 这个已在限位外的当前值（不新引入越界）；任何进一步越界仍拒绝。
                keep_small_offset = (
                    abs(tgt_f - cur_f) <= 1e-6
                    and (lo - self.joint_limit_tol_deg) <= cur_f <= (hi + self.joint_limit_tol_deg))
                if not keep_small_offset:
                    raise MotionSafetyError(
                        f"j{i + 1} 目标 {tgt_f:.2f}° 超出软限位 [{lo}, {hi}]°")
            d = abs(tgt_f - cur_f)
            if d > self.max_joint_step_deg:
                raise MotionSafetyError(
                    f"j{i + 1} 单次变化 {d:.2f}° 超过上限 {self.max_joint_step_deg}°")
            deltas.append(d)
        return tuple(deltas)

    def check_gripper(self, open_mm: float) -> float:
        """夹爪目标行程必须在 [0, max_open_mm]。"""
        v = float(open_mm)
        if not math.isfinite(v) or not (0.0 <= v <= self.gripper.max_open_mm):
            raise MotionSafetyError(
                f"夹爪目标 {open_mm}mm 越界（允许 0~{self.gripper.max_open_mm}mm）")
        return v

    def check_state_ready(self, state: StateLike | None, now_ns: int, *,
                          require_can_mode: bool, require_enabled: Any = None) -> None:
        """运动前状态就绪检查：反馈新鲜 / 模式正确 / 无异常。"""
        if state is None:
            raise MotionSafetyError("没有机械臂状态反馈，禁止发送运动指令")
        age = (now_ns - state.host_ns) * 1e-9
        if age > self.feedback_lost_s:
            raise MotionSafetyError(f"状态反馈已过期 {age * 1000:.0f}ms（>{self.feedback_lost_s}s）")
        if state.arm_status != 0:
            raise MotionSafetyError(f"机械臂 arm_status=0x{state.arm_status:02X}（非 NORMAL），禁止运动")
        if require_can_mode and state.ctrl_mode != 0x01:
            raise MotionSafetyError(
                f"当前 ctrl_mode=0x{state.ctrl_mode:02X}，不是 CAN 控制模式(0x01)")
        if require_enabled is not None and not require_enabled:
            raise MotionSafetyError("电机未全部使能，禁止运动")

    def check_jump(self, reference_pose: Sequence[float], current_pose: Sequence[float],
                   what: str = "") -> tuple[float, float]:
        """护栏：相对参考位姿的突发跳变检查（使能/保持阶段最关键）。"""
        dp, dr = pose_delta(reference_pose, current_pose)
        if dp > self.jump_pos_mm or dr > self.jump_rot_deg:
            raise MotionSafetyError(
                f"{what}位姿跳变超限：Δpos={dp:.2f}mm (>{self.jump_pos_mm}mm) "
                f"Δrot={dr:.2f}° (>{self.jump_rot_deg}°)")
        return dp, dr

    def check_rate(self, now_s: float, last_cmd_s: float | None) -> None:
        """两次独立运动 API 调用之间必须有最小间隔，避免连发/高频。"""
        if last_cmd_s is None:
            return
        gap = now_s - last_cmd_s
        if gap < self.cmd_min_interval_s:
            raise MotionSafetyError(
                f"运动指令过于频繁：间隔 {gap:.3f}s < {self.cmd_min_interval_s}s")

    def as_dict(self) -> dict[str, Any]:
        """便于自检脚本打印。"""
        return {
            "workspace_mm": {k: list(v) for k, v in self.workspace_mm.items()},
            "joint_limits_deg": [list(v) for v in self.joint_limits_deg],
            "max_step_mm": self.max_step_mm,
            "max_step_deg": self.max_step_deg,
            "max_joint_step_deg": self.max_joint_step_deg,
            "max_speed_percent": self.max_speed_percent,
            "timeout_s": [self.min_timeout_s, self.max_timeout_s],
            "tolerance": {
                "pos_mm": self.tol_pos_mm, "rot_deg": self.tol_rot_deg,
                "joint_deg": self.tol_joint_deg, "gripper_mm": self.tol_gripper_mm,
                "settle_s": self.settle_s,
            },
            "guard": {
                "jump_pos_mm": self.jump_pos_mm, "jump_rot_deg": self.jump_rot_deg,
                "feedback_lost_s": self.feedback_lost_s,
                "cmd_min_interval_s": self.cmd_min_interval_s,
            },
            "send_hz": self.send_hz,
            "gripper": {
                "max_open_mm": self.gripper.max_open_mm,
                "open_mm": self.gripper.open_mm,
                "half_mm": self.gripper.half_mm,
                "close_mm": self.gripper.close_mm,
                "effort": self.gripper.effort,
            },
        }
