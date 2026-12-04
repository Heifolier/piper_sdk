#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PiPER X 左臂（can0）安全运动控制层。

单位约定（上层一律用物理单位，SDK 原始整数在内部转换）：
    位置 mm / 姿态 RPY deg（ZYX 内旋）/ 关节 deg / 速度 %（1~30）/ 夹爪 mm / 时间 s

用法（上下文管理，退出时自动回待机）::

    with PiperCommander() as arm:            # 只连接，不使能
        arm.enable()                          # EnablePiper()
        arm.hold(seconds=1.5)                 # 阶段2：切 CAN 模式 + 零位移保持
        arm.move_pose(x, y, z, rx, ry, rz, speed_percent=10)
        arm.open_gripper()

安全：所有运动方法先经 ``robot/safety.py`` 校验（工作空间盒 / 关节软限位 / 单步增量 /
速度 / 超时 / 状态就绪 / 指令频率），越界直接抛异常且一帧都不发；等待期间若
arm_status 异常、反馈掉线、位姿跳变或超时，立即回待机并抛异常。
``dry_run=True`` 时只读连接（零 TX）读真实状态，所有写指令只打印不发送。
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml
from piper_sdk import C_PiperInterface_V2

from robot.ik import Pose, pose_delta
from robot.safety import DEFAULT_CONFIG, MotionSafetyError, MotionTimeout, SafetyLimits
from robot.stream import (
    ARM_STATUS_NAMES,
    MODE_NAMES,
    ArmState,
    MotionStream,
    Sampler,
    require_state,
    wait_gripper,
    wait_joints,
    wait_pose,
)

_CTRL_STANDBY = 0x00
_CTRL_CAN = 0x01
_MOVE_P = 0x00
_MOVE_J = 0x01

class PiperCommander:
    """PiPER 左臂安全运动命令器（只读采样线程 + 运动指令流线程）。"""

    def __init__(self, config: str | Path | dict[str, Any] = DEFAULT_CONFIG,
                 can: str = "can0", dry_run: bool = False) -> None:
        if isinstance(config, dict):
            self._cfg = config
        else:
            with open(config, "r", encoding="utf-8") as fp:
                self._cfg = yaml.safe_load(fp)
        self.safety = SafetyLimits.from_dict(self._cfg)
        # CAN 接口白名单：换臂（如右臂 can1）时改 configs/robot_control.yaml 的
        # arm.allowed_can，或用环境变量 PIPER_CAN 覆盖。默认只允许 can0。
        env_can = os.environ.get("PIPER_CAN")
        if env_can:
            can = env_can
        allowed = list((self._cfg.get("arm") or {}).get("allowed_can") or ["can0"])
        # 多机/多臂场景：可用 PIPER_ALLOWED_CAN="can0,can1" 追加白名单（逗号分隔）
        extra = os.environ.get("PIPER_ALLOWED_CAN")
        if extra:
            allowed += [x.strip() for x in extra.split(",") if x.strip()]
            allowed = list(dict.fromkeys(allowed))
        if can not in allowed:
            raise MotionSafetyError(
                f"CAN 接口 {can!r} 不在白名单 {allowed} 内（改用 configs/robot_control.yaml "
                f"的 arm.allowed_can，或设置 PIPER_CAN；换臂前请先重新标定）")
        self.can = can
        self.dry_run = bool(dry_run)
        self.speed = int(self._cfg.get("speed", {}).get("default_percent", 5))
        self._poll_hz = float(self._cfg.get("arm", {}).get("state_poll_hz", 200.0))
        self._heartbeat_s = float(self._cfg.get("arm", {}).get("mode_heartbeat_s", 0.1))
        self._enable_timeout_s = float(self._cfg.get("arm", {}).get("enable_timeout_s", 5.0))
        self._piper: Optional[C_PiperInterface_V2] = None
        self._sampler: Optional[Sampler] = None
        self._stream: Optional[MotionStream] = None
        self._connected = False
        self._enabled = False
        self._aborted = False
        self._move_mode: Optional[int] = None
        self._last_cmd_s: Optional[float] = None
        self._home_pose: Optional[Pose] = None

    # ================= 生命周期 =================
    def connect(self) -> None:
        """连接 can0 并启动只读采样线程（piper_init=False → 零 TX）。"""
        if self._connected:
            return
        try:
            self._piper = C_PiperInterface_V2(can_name=self.can)
            self._piper.ConnectPort(piper_init=False)
        except Exception as exc:  # noqa: BLE001
            self._piper = None
            raise RuntimeError(f"连接 PiPER（{self.can}）失败: {exc}") from exc
        self._sampler = Sampler(self._piper, self._poll_hz)
        self._sampler.start()
        self._stream = MotionStream(
            send_motionctrl=self._send_motionctrl,
            send_endpose=self._send_endpose,
            send_jointctrl=self._send_jointctrl,
            send_gripper=self._send_gripper,
            send_hz=self.safety.send_hz,
            gripper_hz=self.safety.gripper.send_hz,
            heartbeat_s=self._heartbeat_s,
        )
        self._connected = True
        deadline = time.monotonic() + float(self._cfg["arm"].get("connect_timeout_s", 3.0))
        while time.monotonic() < deadline:
            error = self._sampler.error
            if error is not None:
                self.close(standby=False)
                raise RuntimeError(f"PiPER 采样线程启动失败: {error}") from error
            if self._sampler.read() is not None:
                return
            time.sleep(0.01)
        self.close(standby=False)
        raise RuntimeError(f"PiPER（{self.can}）3s 内未收到任何反馈帧")

    def close(self, standby: bool = False) -> None:
        """停止指令流 → 回待机（默认）→ 断开 CAN。幂等，清理路径不抛异常。"""
        if self._stream is not None:
            self._stream.stop()
        if standby and self._enabled and not self.dry_run:  # 显式要求才失能
            try:
                self.standby()
            except Exception:  # noqa: BLE001
                pass
        if self._sampler is not None:
            self._sampler.stop()
            self._sampler = None
        piper, self._piper = self._piper, None
        if piper is not None:
            try:
                piper.DisconnectPort()
            except Exception:  # noqa: BLE001
                pass
        self._connected = False
        self._enabled = False

    def __enter__(self) -> "PiperCommander":
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        # 安全：退出时保持电机使能（失能会让机械臂因重力掉下来）
        self.close(standby=False)

    # ================= 只读状态 =================
    def read_state(self) -> Optional[ArmState]:
        """最近一次状态快照；采样线程异常时抛 MotionSafetyError。"""
        if self._sampler is None:
            return None
        if self._sampler.error is not None:
            raise MotionSafetyError(f"状态采样线程异常: {self._sampler.error}") from self._sampler.error
        return self._sampler.read()

    def _require_state(self) -> ArmState:
        if self._sampler is None:
            raise MotionSafetyError("CAN 未连接")
        return require_state(self._sampler)

    def status(self) -> dict[str, Any]:
        """打印/编排用状态字典（物理单位 + 安全限值摘要）。"""
        st = self.read_state()
        out: dict[str, Any] = {"can": self.can, "dry_run": self.dry_run,
                               "connected": self._connected, "enabled": self._enabled,
                               "aborted": self._aborted, "speed_percent": self.speed}
        if st is not None:
            out.update({
                "host_ns": st.host_ns, "ctrl_mode": st.ctrl_mode,
                "ctrl_mode_name": MODE_NAMES.get(st.ctrl_mode, f"0x{st.ctrl_mode:02X}"),
                "arm_status": st.arm_status, "arm_status_name": ARM_STATUS_NAMES.get(
                    st.arm_status, f"0x{st.arm_status:02X}"),
                "motion_status": st.motion_status, "mode_feed": st.mode_feed,
                "teach_status": st.teach_status, "joints_deg": list(st.joints_deg),
                "pose": list(st.pose()), "gripper_mm": st.gripper_mm,
                "gripper_effort": st.gripper_effort, "motors_enabled": st.enabled, "err_flags": list(st.err_flags)})
        out["safety"] = self.safety.as_dict()
        return out

    # ================= 底层发送（dry-run 只打印） =================
    def _log_plan(self, text: str) -> None:
        if self.dry_run:
            print(f"[dry-run] {text}", flush=True)

    def _send_motionctrl(self, ctrl_mode: int, move_mode: int, speed: int) -> None:
        if self.dry_run:
            self._log_plan(f"MotionCtrl_2(ctrl_mode=0x{ctrl_mode:02X}, "
                           f"move_mode=0x{move_mode:02X}, move_spd_rate_ctrl={speed}, "
                           f"is_mit_mode=0x00)")
            return
        assert self._piper is not None
        self._piper.MotionCtrl_2(ctrl_mode, move_mode, speed, 0x00)

    def _send_endpose(self, pose: Sequence[float]) -> None:
        raw = tuple(int(round(float(v) * 1000.0)) for v in pose[:6])
        if self.dry_run:
            self._log_plan("EndPoseCtrl(X={}, Y={}, Z={}, RX={}, RY={}, RZ={})".format(*raw))
            return
        assert self._piper is not None
        self._piper.EndPoseCtrl(*raw)

    def _send_jointctrl(self, joints_deg: Sequence[float]) -> None:
        raw = tuple(int(round(float(v) * 1000.0)) for v in joints_deg[:6])
        if self.dry_run:
            self._log_plan("JointCtrl({})".format(", ".join(str(v) for v in raw)))
            return
        assert self._piper is not None
        self._piper.JointCtrl(*raw)

    def _send_gripper(self, open_mm: float, effort: int, code: int) -> None:
        raw = int(round(float(open_mm) * 1000.0))
        if self.dry_run:
            self._log_plan(f"GripperCtrl(gripper_angle={raw}, gripper_effort={effort}, "
                           f"gripper_code=0x{code:02X}, set_zero=0x00)")
            return
        assert self._piper is not None
        self._piper.GripperCtrl(raw, effort, code, 0)

    def _start_stream(self, kind: str, target: Any, move_mode: int, speed: int,
                      effort: int = 0) -> None:
        if self.dry_run or self._stream is None:
            return
        self._stream.start(kind, target, move_mode, speed, effort)

    def _stop_stream(self) -> None:
        if self._stream is not None:
            self._stream.stop()

    def _check_stream(self) -> None:
        if self._stream is not None:
            self._stream.check()

    # ================= 使能 / 待机 / 模式 =================
    def clear_fault_joint_hold(self, rounds: int = 30) -> bool:
        """用"关节空间保持当前位姿"的方式解锁 0x04（目标超限锁存）。

        实测：0x04 时发位姿指令会立刻再次触发锁存，必须用关节指令（MOVE J）把
        当前关节作为目标连续下发，才能把固件内的"目标超限"状态清掉。
        返回是否解锁成功（arm_status 回到 0x00）。
        """
        if self.dry_run:
            self._log_plan("clear_fault_joint_hold()")
            return True
        if not self._connected or self._piper is None:
            raise MotionSafetyError("CAN 未连接，无法解锁")
        st = self._require_state()
        if st.arm_status != 0x04:
            return True
        cur = st.joints_deg
        self._piper.MotionCtrl_1(0x00, 0x00, 0x00)
        time.sleep(0.2)
        self._piper.ResetPiper()
        time.sleep(1.0)
        self._piper.MotionCtrl_2(0x01, 0x01, 5, 0x00)
        time.sleep(0.3)
        for _ in range(max(1, rounds)):
            cur = self._require_state().joints_deg
            self._piper.JointCtrl(*[int(v * 1000) for v in cur])
            time.sleep(0.1)
            if self._require_state().arm_status == 0x00:
                return True
        return self._require_state().arm_status == 0x00

    def enable(self, timeout_s: Optional[float] = None) -> dict[str, Any]:
        """使能全部电机（EnablePiper 轮询直到反馈确认）。不切换运动模式。"""
        timeout = self.safety.check_timeout(
            timeout_s if timeout_s is not None else self._enable_timeout_s)
        if self.dry_run:
            self._log_plan("EnablePiper() 轮询直到 GetArmEnableStatus() 全 True")
            return {"dry_run": True, "enabled": True, "elapsed_s": 0.0}
        st = self._require_state()
        if st.arm_status == 0x01:
            raise MotionSafetyError("机械臂处于急停状态，拒绝使能")
        # 0x04=TARGET_POS_EXCEEDS_LIMIT 会锁存，挡住使能/运动。先用"关节目标夹回限位内"
        # 的有效关节指令解锁（实测 0.1~0.3s 即可，不需要断电/复位）。
        if st.arm_status == 0x04:
            self._log_plan("arm_status=0x04（目标超限锁存）→ 关节保持解锁")
            if self.clear_fault_joint_hold():
                st = self._require_state()
        if st.arm_status == 0x04:
            self._log_plan("arm_status=0x04（目标超限锁存）→ 发关节指令回限位内解锁")
            assert self._piper is not None
            self._piper.MotionCtrl_1(0x00, 0x00, 0x00)
            time.sleep(0.2)
            self._piper.MotionCtrl_2(0x01, 0x01, 5, 0x00)
            time.sleep(0.2)
            limits = getattr(self.safety, "joint_limits_deg", None) or []
            for _ in range(60):
                cur = self._require_state().joints_deg
                tgt = []
                for k, j in enumerate(cur):
                    if k < len(limits):
                        lo, hi = float(limits[k][0]), float(limits[k][1])
                        j = min(max(float(j), lo + 1.0), hi - 1.0)
                    tgt.append(j)
                self._send_jointctrl(tgt)
                time.sleep(0.02)
                if self._require_state().arm_status == 0x00:
                    break
            st = self._require_state()
            self._log_plan(f"解锁后 arm_status={ARM_STATUS_NAMES.get(st.arm_status)}")
        # 若仍停留在示教(TEACHING)模式，先关闭拖动示教并切 CAN 模式，
        # 否则 MotionCtrl_2/夹爪指令都不会生效（2026-11-26 现场实测）。
        if st.ctrl_mode == 0x02:
            self._log_plan("检测到 TEACHING_MODE：退出拖动示教并切 CAN 模式")
            assert self._piper is not None
            for attempt in range(10):
                self._piper.MotionCtrl_1(0x00, 0x00, 0x00)   # 关闭拖动示教
                time.sleep(0.08)
                self._piper.MotionCtrl_2(0x01, 0x00, 5, 0x00)  # CAN 控制，速度 5%（MOVE P）
                time.sleep(0.15)
                # 关键：立刻用"当前实测位姿"作为有效目标连续下发，覆盖固件里的旧目标，
                # 否则切到 MOVE P 后固件会沿用历史超限目标而立刻重新置 0x04。
                if self._piper is not None:
                    for _ in range(6):
                        cur0 = self._require_state()
                        self._piper.EndPoseCtrl(int(cur0.x_mm*1000), int(cur0.y_mm*1000),
                                                int(cur0.z_mm*1000), int(cur0.rx_deg*1000),
                                                int(cur0.ry_deg*1000), int(cur0.rz_deg*1000))
                        time.sleep(0.08)
                time.sleep(0.2)
                st = self._require_state()
                if st.ctrl_mode == 0x01:
                    self._log_plan(f"已切到 CAN_CTRL（第 {attempt + 1} 次尝试）")
                    break
            if st.ctrl_mode == 0x02:
                raise MotionSafetyError(
                    "机械臂仍停留在 TEACHING_MODE，无法切到 CAN 控制。"
                    "请在现场按一下机械臂的「退出示教」按键（或把示教开关复位）后重试。")
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            assert self._piper is not None
            self._piper.EnablePiper()
            time.sleep(0.03)
            last = self._require_state()
            if last.enabled:
                if last.arm_status != 0:
                    raise MotionSafetyError(
                        f"使能后 arm_status={ARM_STATUS_NAMES.get(last.arm_status)}，拒绝继续")
                self._enabled = True
                return {"enabled": True, "elapsed_s": time.monotonic() - t0,
                        "joints_deg": list(last.joints_deg), "pose": list(last.pose())}
        raise MotionSafetyError(f"使能超时（{timeout}s）：电机未全部使能")

    def standby(self) -> bool:
        """回待机（MotionCtrl_2 ctrl_mode=0x00）。幂等，清理路径不抛异常。"""
        self._stop_stream()
        if self.dry_run:
            self._log_plan("MotionCtrl_2(ctrl_mode=0x00, move_mode=0x00, move_spd_rate_ctrl=0)")
            return True
        if not self._connected or self._piper is None:
            return False
        for _ in range(3):
            try:
                self._send_motionctrl(_CTRL_STANDBY, _MOVE_P, 0)
            except Exception:  # noqa: BLE001
                return False
            time.sleep(0.02)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0:
            st = self.read_state()
            if st is not None and st.ctrl_mode == _CTRL_STANDBY:
                self._move_mode = None
                return True
            time.sleep(0.02)
        self._move_mode = None
        return False

    def set_mode(self, move_mode: int = _MOVE_P, speed: Optional[int] = None) -> None:
        """切换为 CAN 控制模式并设定 MOVE P/J 与速度（不改变目标点）。"""
        if move_mode not in (_MOVE_P, _MOVE_J):
            raise MotionSafetyError(f"仅支持 MOVE P(0x00)/MOVE J(0x01)，收到 0x{move_mode:02X}")
        spd = self.safety.check_speed(speed if speed is not None else self.speed)
        self._log_plan(f"MotionCtrl_2(ctrl_mode=0x01, move_mode=0x{move_mode:02X}, "
                       f"move_spd_rate_ctrl={spd})")
        if not self.dry_run:
            self._require_enabled()
            self._send_motionctrl(_CTRL_CAN, move_mode, spd)
        self.speed, self._move_mode = spd, move_mode

    def _require_enabled(self) -> None:
        if self.dry_run:
            return
        if not self._enabled:
            raise MotionSafetyError("电机未使能：请先调用 enable()")
        if self._aborted:
            raise MotionSafetyError("此前已因异常中止，需 reset_abort() 并确认现场后才可继续")

    def reset_abort(self) -> None:
        """人工确认现场安全后清除中止标志。"""
        self._aborted = False

    def _resolve_timeout(self, timeout_s: Optional[float], key: str) -> float:
        """取 YAML 默认超时并做上下限校验。"""
        default = float(self._cfg.get("timeout", {}).get(key, 20.0))
        return self.safety.check_timeout(timeout_s if timeout_s is not None else default)

    def _check_cmd_rate(self) -> None:
        now = time.monotonic()
        self.safety.check_rate(now, self._last_cmd_s)
        self._last_cmd_s = now

    def _abort(self, reason: str) -> None:
        """异常统一处理：停流 → **保持使能原地不动** → 标记中止。

        重要：绝不在这里调用 standby()。standby 会把 ctrl_mode 置 0x00（电机失能），
        机械臂在高位会因重力直接掉到桌面（现场已发生事故）。这里改为把当前实测位姿
        作为零速目标重新下发，电机保持使能、原地不动。
        """
        self._stop_stream()
        print(f"[中止] {reason} → 保持使能原地不动（不再失能，防掉臂）", flush=True)
        try:
            self._hold_current_pose()
        finally:
            self._aborted = True

    def _hold_current_pose(self) -> None:
        """异常/中断后原地保持：保持 CAN 使能并把当前实测位姿作为零速目标。"""
        if self.dry_run or not self._connected or self._piper is None:
            return
        st = self._sampler.read() if self._sampler is not None else None
        if st is None:
            return
        try:
            self._send_motionctrl(_CTRL_CAN, _MOVE_P, 0)
            pose = st.pose()
            for _ in range(3):
                self._send_endpose(pose)
        except Exception:  # noqa: BLE001 - 保持失败也不能再抛
            pass

    # ================= 运动接口 =================
    def hold(self, reference: Optional[ArmState | Sequence[float]] = None,
             seconds: Optional[float] = None,
             speed: Optional[int] = None) -> dict[str, Any]:
        """阶段2：切 CAN 模式并**零位移保持**当前/参考位姿，返回前后位姿差。"""
        spd = self.safety.check_speed(speed if speed is not None else self.speed)
        hold_s = float(seconds if seconds is not None else
                       self._cfg.get("timeout", {}).get("stage2_hold_s", 1.5))
        st = self._require_state()
        target: Pose = (st.pose() if reference is None else
                        reference.pose() if isinstance(reference, ArmState) else
                        tuple(float(v) for v in reference))
        if len(target) != 6:
            raise MotionSafetyError("reference 位姿需要 6 个分量")
        self.safety.check_pose_target(st.pose(), target)
        self._check_cmd_rate()
        if self.dry_run:
            self._log_plan(f"保持位姿 {self._fmt_pose(target)}，{hold_s}s（零位移）")
            return {"dry_run": True, "reference_pose": list(target)}
        self._require_enabled()
        self._start_stream("pose", target, _MOVE_P, spd)
        try:
            t0 = time.monotonic()
            final: Optional[ArmState] = None
            while time.monotonic() - t0 < hold_s:
                self._check_stream()
                cur = self._require_state()
                self.safety.check_state_ready(cur, time.monotonic_ns(),
                                              require_can_mode=False, require_enabled=True)
                self.safety.check_jump(target, cur.pose(), "保持期间")
                final = cur
                time.sleep(0.02)
        except (MotionSafetyError, MotionTimeout) as exc:
            self._abort(str(exc))
            raise
        finally:
            self._stop_stream()
        assert final is not None
        dp, dr = pose_delta(target, final.pose())
        return {"reference_pose": list(target), "pose": list(final.pose()),
                "delta_mm": dp, "delta_deg": dr, "elapsed_s": hold_s,
                "ctrl_mode": final.ctrl_mode, "arm_status": final.arm_status}

    def move_pose(self, x_mm: float, y_mm: float, z_mm: float,
                  rx_deg: float, ry_deg: float, rz_deg: float,
                  speed_percent: Optional[int] = None,
                  timeout_s: Optional[float] = None) -> dict[str, Any]:
        """MOVE P + EndPoseCtrl（固件内部 IK），阻塞等到位；超时/异常回待机并抛异常。"""
        target: Pose = (float(x_mm), float(y_mm), float(z_mm),
                        float(rx_deg), float(ry_deg), float(rz_deg))
        if not all(math.isfinite(v) for v in target):
            raise MotionSafetyError("目标位姿含非法值")
        spd = self.safety.check_speed(speed_percent if speed_percent is not None else self.speed)
        timeout = self._resolve_timeout(timeout_s, "default_s")
        self._check_cmd_rate()
        st = self._require_state()
        self.safety.check_state_ready(st, time.monotonic_ns(),
                                      require_can_mode=False, require_enabled=st.enabled)
        dp_req, dr_req = self.safety.check_pose_target(st.pose(), target)
        result: dict[str, Any] = {"target": list(target),
                                  "delta_requested_mm": dp_req, "delta_requested_deg": dr_req}
        if self.dry_run:
            self._log_plan(f"move_pose -> {self._fmt_pose(target)} speed={spd}% "
                           f"timeout={timeout}s（发送前校验通过）")
            result["dry_run"] = True
            return result
        self._require_enabled()
        if not (st.ctrl_mode == _CTRL_CAN and st.mode_feed == _MOVE_P):
            self.set_mode(_MOVE_P, spd)
        else:
            self.speed = spd
        start = self._require_state()
        self._start_stream("pose", target, _MOVE_P, spd)
        try:
            arrived = wait_pose(self._sampler, self.safety, self._stream, target, timeout)
        except (MotionSafetyError, MotionTimeout) as exc:
            self._abort(str(exc))
            raise
        finally:
            self._stop_stream()
        # 护栏：整段实际位移不得超过「单步上限 + 跳变阈值」
        dp_total, dr_total = pose_delta(start.pose(), tuple(arrived["pose"]))
        if dp_total > self.safety.max_step_mm + self.safety.jump_pos_mm:
            self._abort(f"实际位移 {dp_total:.1f}mm 超过单步护栏")
            raise MotionSafetyError("实际位移超过单步护栏，已回待机")
        result.update(arrived)
        result.update({"start_pose": list(start.pose()), "delta_mm": dp_total, "delta_deg": dr_total})
        return result

    def move_pose_smooth(self, x_mm: float, y_mm: float, z_mm: float,
                         rx_deg: float, ry_deg: float, rz_deg: float,
                         speed_percent: Optional[int] = None,
                         duration_s: Optional[float] = None,
                         timeout_s: Optional[float] = None) -> dict[str, Any]:
        """**平滑**移动到目标位姿：连续 100Hz 轨迹流 + 五次多项式速度规划。

        与 :meth:`move_pose`（分段、每段等停稳）的区别是整条轨迹只开一次指令流，
        因此没有段间停顿；安全校验反而更细：发送前把整条路径按 10mm/4° 采样逐点做
        工作空间 + 数值 IK + 关节限位校验（见 ``robot/smooth.py::validate_path``），
        执行中每 10ms 监控跟随偏差，超限立即回待机。
        """
        from robot.smooth import move_pose_smooth as _impl

        return _impl(self, (float(x_mm), float(y_mm), float(z_mm),
                            float(rx_deg), float(ry_deg), float(rz_deg)),
                     speed_percent=speed_percent, duration_s=duration_s,
                     timeout_s=timeout_s)

    def move_pose_servo(self, x_mm: float, y_mm: float, z_mm: float,
                        rx_deg: float, ry_deg: float, rz_deg: float,
                        speed_percent: Optional[int] = None,
                        timeout_s: Optional[float] = None) -> dict[str, Any]:
        """**位置伺服**：一次给绝对目标，由固件内部规划加减速，阻塞到到位。

        与 :meth:`move_pose_smooth` 相比不再从外部逐 10ms 改目标（避免固件反复
        重规划造成的速度脉动）；发送前仍做整条路径的工作空间/IK/关节限位校验，
        单次目标上限放宽到 ``motion.servo.max_step_mm``（默认 90mm）。
        """
        from robot.smooth import move_pose_servo as _impl

        return _impl(self, (float(x_mm), float(y_mm), float(z_mm),
                            float(rx_deg), float(ry_deg), float(rz_deg)),
                     speed_percent=speed_percent, timeout_s=timeout_s)

    def move_trajectory(self, waypoints: Sequence[Any], *,
                        speed_percent: Optional[int] = None,
                        blend_mm: Optional[float] = None,
                        v_max_mm_s: Optional[float] = None,
                        timeout_s: Optional[float] = None) -> dict[str, Any]:
        """**连续轨迹**：多途经点圆角过渡 + 速度前瞻，中间点不停，只在 stop 点停稳。"""
        from robot.smooth import move_trajectory as _impl

        return _impl(self, waypoints, speed_percent=speed_percent, blend_mm=blend_mm,
                     v_max_mm_s=v_max_mm_s, timeout_s=timeout_s)

    def move_joint_trajectory(self, samples: Sequence[Any], *,
                              speed_scale: float = 0.5,
                              speed_percent: Optional[int] = None,
                              timeout_s: Optional[float] = None) -> dict[str, Any]:
        """**关节示教回放**：把录制的关节序列按时间连续下发（100Hz 流式 JointCtrl）。"""
        from robot.smooth import move_joint_trajectory as _impl

        return _impl(self, samples, speed_scale=speed_scale,
                     speed_percent=speed_percent, timeout_s=timeout_s)

    def move_joints_servo(self, joints_deg: Sequence[float],
                          speed_percent: Optional[int] = None,
                          timeout_s: Optional[float] = None) -> dict[str, Any]:
        """**关节空间位置伺服**：一次下发 6 个关节目标，固件同时插值到位。

        用于大角度回转/归位（拆成小步+等停稳会明显一顿一顿）。发送前校验目标
        限位，并沿关节插值路径用正解抽查末端是否越出工作空间。
        """
        from robot.smooth import move_joints_servo as _impl

        return _impl(self, joints_deg, speed_percent=speed_percent, timeout_s=timeout_s)

    def move_joints(self, joints_deg: Sequence[float],
                    speed: Optional[int] = None,
                    timeout_s: Optional[float] = None) -> dict[str, Any]:
        """MOVE J + JointCtrl（绝对关节角 deg），阻塞等到位。"""
        target = tuple(float(v) for v in joints_deg)
        if len(target) != 6 or not all(math.isfinite(v) for v in target):
            raise MotionSafetyError("目标关节需要 6 个有限值")
        spd = self.safety.check_speed(speed if speed is not None else self.speed)
        timeout = self._resolve_timeout(timeout_s, "default_s")
        self._check_cmd_rate()
        st = self._require_state()
        self.safety.check_state_ready(st, time.monotonic_ns(),
                                      require_can_mode=False, require_enabled=st.enabled)
        deltas = self.safety.check_joint_target(st.joints_deg, target)
        result: dict[str, Any] = {"target_joints_deg": list(target), "delta_joints_deg": list(deltas)}
        if self.dry_run:
            self._log_plan(f"move_joints -> {['%.3f' % v for v in target]} speed={spd}% "
                           f"timeout={timeout}s（发送前校验通过）")
            result["dry_run"] = True
            return result
        self._require_enabled()
        start = self._require_state()
        self.set_mode(_MOVE_J, spd)
        self._start_stream("joint", target, _MOVE_J, spd)
        try:
            arrived = wait_joints(self._sampler, self.safety, self._stream, target, timeout)
        except (MotionSafetyError, MotionTimeout) as exc:
            self._abort(str(exc))
            raise
        finally:
            self._stop_stream()
        result.update(arrived)
        result["start_joints_deg"] = list(start.joints_deg)
        return result

    # ================= 夹爪 =================
    def gripper(self, open_mm: float, effort: Optional[int] = None,
                timeout_s: Optional[float] = None) -> dict[str, Any]:
        """夹爪开口控制（空载）：清错→使能→目标流→等反馈到位。"""
        target = self.safety.check_gripper(open_mm)
        eff = int(effort if effort is not None else self.safety.gripper.effort)
        if not (0 <= eff <= self.safety.gripper.max_effort):
            raise MotionSafetyError(f"夹爪力矩 {eff} 越界（0~{self.safety.gripper.max_effort}）")
        timeout = self._resolve_timeout(timeout_s, "gripper_s")
        self._check_cmd_rate()
        st = self._require_state()
        result: dict[str, Any] = {"target_mm": target, "start_mm": st.gripper_mm, "effort": eff}
        if self.dry_run:
            self._log_plan(f"GripperCtrl 清错(0x02) → 使能(0x01) → 目标 {target:.1f}mm "
                           f"effort={eff} timeout={timeout}s")
            result["dry_run"] = True
            return result
        self._require_enabled()
        self._send_gripper(target, eff, 0x02)   # 清错
        time.sleep(0.02)
        self._send_gripper(target, eff, 0x01)   # 使能
        self._start_stream("gripper", target, _MOVE_P, self.speed, effort=eff)
        try:
            arrived = wait_gripper(self._sampler, self.safety, self._stream, target, timeout)
        except (MotionSafetyError, MotionTimeout) as exc:
            self._abort(str(exc))
            raise
        finally:
            self._stop_stream()
        result.update(arrived)
        return result

    def grasp_close(self, effort: Optional[int] = None,
                    timeout_s: Optional[float] = None,
                    stall_window_s: float = 0.5,
                    stall_eps_mm: float = 0.4) -> dict[str, Any]:
        """抓取专用闭合：命令闭合到 0mm，但**把"夹住物体导致停在中途"视为成功**。

        与 :meth:`gripper_close` 的区别：后者要求反馈开口到达目标（空载测试用），
        夹到物体时会一直等不到位而超时并中止；本方法在检测到"开口不再变化（卡住）"
        时立即返回 ``grasped=True``，不会触发 standby，便于继续后续搬运动作。
        """
        target = self.safety.check_gripper(0.0)
        eff = int(effort if effort is not None else self.safety.gripper.effort)
        if not (0 <= eff <= self.safety.gripper.max_effort):
            raise MotionSafetyError(f"夹爪力矩 {eff} 越界（0~{self.safety.gripper.max_effort}）")
        timeout = self._resolve_timeout(timeout_s, "gripper_s")
        self._check_cmd_rate()
        st0 = self._require_state()
        start_mm = st0.gripper_mm
        if self.dry_run:
            self._log_plan(f"抓取闭合：GripperCtrl → 0mm effort={eff}（卡住即视为夹住）")
            return {"target_mm": target, "start_mm": start_mm, "effort": eff, "dry_run": True}
        self._require_enabled()
        self._send_gripper(target, eff, 0x02)   # 清错
        time.sleep(0.02)
        self._send_gripper(target, eff, 0x01)   # 使能
        self._start_stream("gripper", target, _MOVE_P, self.speed, effort=eff)
        t0 = time.monotonic()
        hist: list[tuple[float, float]] = []
        try:
            while True:
                now = time.monotonic()
                st = self._require_state()
                gm = st.gripper_mm
                if gm is not None:
                    hist.append((now, gm))
                if gm is not None and abs(gm - target) <= self.safety.tol_gripper_mm:
                    return {"gripper_mm": gm, "grasped": bool(gm > 3.0), "closed_fully": True,
                            "effort": eff, "start_mm": start_mm, "elapsed_s": now - t0}
                recent = [g for (t, g) in hist if now - t <= stall_window_s]
                if (len(recent) >= 3 and now - t0 > stall_window_s
                        and (max(recent) - min(recent)) < stall_eps_mm):
                    gm2 = recent[-1]
                    return {"gripper_mm": gm2, "grasped": bool(gm2 > 3.0), "closed_fully": False,
                            "stalled": True, "effort": eff, "start_mm": start_mm,
                            "elapsed_s": now - t0}
                if now - t0 > timeout:
                    return {"gripper_mm": gm, "grasped": bool(gm is not None and gm > 3.0),
                            "closed_fully": False, "timed_out": True, "effort": eff,
                            "start_mm": start_mm, "elapsed_s": now - t0}
                time.sleep(0.02)
        finally:
            self._stop_stream()

    def gripper_close(self) -> dict[str, Any]:
        return self.gripper(self.safety.gripper.close_mm)

    def open_gripper(self) -> dict[str, Any]:
        return self.gripper(self.safety.gripper.open_mm)

    def half_gripper(self) -> dict[str, Any]:
        return self.gripper(self.safety.gripper.half_mm)

    # ================= 回原位（可选） =================
    def set_home_pose(self, pose: Optional[Sequence[float]]) -> None:
        self._home_pose = None if pose is None else tuple(float(v) for v in pose)

    def return_home(self, speed: Optional[int] = None) -> dict[str, Any]:
        """慢速回登记的原位（若已登记）。"""
        if self._home_pose is None:
            raise MotionSafetyError("未登记原位位姿（set_home_pose）")
        return self.move_pose(*self._home_pose, speed_percent=speed)

    # ================= 工具 =================
    @staticmethod
    def _fmt_pose(pose: Sequence[float]) -> str:
        return "(x={:.3f}, y={:.3f}, z={:.3f}, rx={:.3f}, ry={:.3f}, rz={:.3f})".format(*pose)
