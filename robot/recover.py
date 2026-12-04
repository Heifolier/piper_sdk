#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""示教模式拖出关节软限位后的安全恢复（arm_status=0x04 TARGET_POS_EXCEEDS_LIMIT）。

背景（2026-11-26 真机实测）：
    示教模式下人手可以把关节拖到名义限位之外（实测 j2≈-0.9°、j3≈+1.4°）。
    此时切到 CAN 位置控制、下发 EndPoseCtrl 当前位姿，固件 IK 解出的关节仍超限，
    臂会报 ``arm_status=0x04`` 并可能有一个小位移；该状态在示教模式下会残留。
    最快恢复方式是用 **MOVE J + JointCtrl** 直接把超限关节推回限位以内
    （关节目标无需 IK，固件只需校验目标角），动作量仅 1~2°。

安全约束：
    * 只允许在 arm_status ∈ {0x00 NORMAL, 0x04 目标角超限} 时执行；
      其它异常（急停/碰撞/通信异常等）一律拒绝；
    * 恢复目标 = 当前关节，仅把越界关节夹回「限位内 1°」；**不下发目标零位**，
      避免大角度/大幅度运动；
    * 单关节变化仍受 ``max_joint_step_deg`` 限制；
    * 100Hz 连续发送 JointCtrl，逐周期检查反馈新鲜度 / arm_status / 超时；
      成功后 arm_status 必须回到 0x00 且关节进入目标容差，否则停流并回待机。
"""
from __future__ import annotations

import time
from typing import Any, Sequence

from robot.safety import MotionSafetyError, MotionTimeout

_STATUS_NORMAL = 0x00
_STATUS_TARGET_EXCEEDS_LIMIT = 0x04
_ALLOWED_STATUS = (_STATUS_NORMAL, _STATUS_TARGET_EXCEEDS_LIMIT)


def _clamp_into_limits(joints_deg: Sequence[float], limits: Sequence[tuple[float, float]],
                       margin_deg: float) -> tuple[float, ...]:
    """把关节角夹到 [lo+margin, hi-margin] 内（用于把示教拖出的越界关节推回）。"""
    target = []
    for i, (joint, (lo, hi)) in enumerate(zip(joints_deg, limits)):
        lo_m, hi_m = lo + margin_deg, hi - margin_deg
        if lo_m > hi_m:
            raise MotionSafetyError(f"j{i + 1} 限位区间过窄，无法留出 {margin_deg}° 余量")
        target.append(min(max(float(joint), lo_m), hi_m))
    return tuple(target)


def recover_joint_limits(arm: Any, *, speed: int | None = None,
                         timeout_s: float | None = None,
                         margin_deg: float = 1.0) -> dict[str, Any]:
    """把示教拖出软限位的关节推回限位内，并确认 arm_status 恢复 NORMAL。

    参数 ``arm`` 为 :class:`robot.control.PiperCommander`（同包内部使用其私有接口）。
    返回 dict：``status_before/after``、``joints_before/after``、``target_joints_deg``、
    ``max_delta_deg``、``elapsed_s``。失败抛 ``MotionSafetyError/MotionTimeout``（已回待机）。
    """
    safety = arm.safety
    limits = safety.joint_limits_deg
    spd = safety.check_speed(speed if speed is not None else min(5, safety.max_speed_percent))
    timeout = safety.check_timeout(timeout_s if timeout_s is not None else 10.0)
    if arm.dry_run:
        st_dry = arm.read_state()
        if st_dry is not None:
            target = _clamp_into_limits(st_dry.joints_deg, limits, margin_deg)
            print(f"[dry-run] MOVE J 关节限位恢复：当前 {['%.3f' % v for v in st_dry.joints_deg]} "
                  f"→ 目标 {['%.3f' % v for v in target]} speed={spd}%")
        return {"dry_run": True}
    if not arm._connected or arm._piper is None:
        raise MotionSafetyError("CAN 未连接，无法恢复")

    # 1) 使能（此处不要求 arm_status 正常，0x04 正是要恢复的对象）
    st = arm._require_state()
    t0 = time.monotonic()
    while not st.enabled:
        arm._piper.EnablePiper()
        time.sleep(0.03)
        st = arm._require_state()
        if time.monotonic() - t0 > timeout:
            raise MotionSafetyError("恢复前使能超时")
    if st.arm_status not in _ALLOWED_STATUS:
        raise MotionSafetyError(
            f"arm_status=0x{st.arm_status:02X} 不属于可恢复范围（仅允许 0x00/0x04）")
    if st.err_flags:
        raise MotionSafetyError(f"存在异常标志 {list(st.err_flags)}，拒绝恢复动作")

    # 2) 目标：只把越界关节夹回限位内，其余保持
    target = _clamp_into_limits(st.joints_deg, limits, margin_deg)
    deltas = safety.check_joint_target(st.joints_deg, target)
    arm._enabled = True
    print(f"[恢复] arm_status=0x{st.arm_status:02X}，MOVE J 目标 "
          f"{['%.3f' % v for v in target]}（最大单关节变化 {max(deltas):.3f}°，速度 {spd}%）",
          flush=True)
    arm._start_stream("joint", target, 0x01, spd)
    status_after = st.arm_status
    try:
        cycle_t0 = time.monotonic()
        while True:
            arm._check_stream()
            now = time.monotonic()
            if now - cycle_t0 > timeout:
                raise MotionTimeout(f"关节限位恢复超时（{timeout}s）")
            cur = arm._require_state()
            if (time.monotonic_ns() - cur.host_ns) * 1e-9 > safety.feedback_lost_s:
                raise MotionSafetyError("恢复期间状态反馈中断")
            status_after = cur.arm_status
            if status_after not in _ALLOWED_STATUS:
                raise MotionSafetyError(
                    f"恢复期间出现 arm_status=0x{status_after:02X}，停止并回待机")
            err = max(abs(a - b) for a, b in zip(cur.joints_deg, target))
            if status_after == _STATUS_NORMAL and err <= safety.tol_joint_deg:
                break
            time.sleep(0.02)
    except (MotionSafetyError, MotionTimeout) as exc:
        arm._stop_stream()
        print(f"[恢复失败] {exc} → 保持使能原地不动（不失能，防掉臂）", flush=True)
        try:
            arm._hold_current_pose()
        except Exception:
            pass
        raise
    finally:
        arm._stop_stream()
    arm._move_mode = 0x01  # 恢复后处于 MOVE J
    after = arm._require_state()
    return {
        "status_before": st.arm_status, "status_after": after.arm_status,
        "joints_before": list(st.joints_deg), "joints_after": list(after.joints_deg),
        "target_joints_deg": list(target), "max_delta_deg": max(deltas),
        "elapsed_s": time.monotonic() - cycle_t0,
    }
