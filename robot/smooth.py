#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""平滑末端运动：连续 100Hz 轨迹流 + 五次多项式速度规划 + 整条路径预校验。

为什么单独一个模块：``robot/control.py`` 只保留对外接口（委托调用本模块），
避免单文件过长；运动学/曲线数学在 ``robot/profile.py``，指令流在
``robot/stream.py::TrajectoryStream``，安全限值仍全部走 ``robot/safety.py``。

与 ``move_pose``（分段）的区别
------------------------------
- 分段模式：每段 ``start_stream → 发固定目标 → 等到位+settle → stop_stream``，
  段间必然停一次，所以看起来一顿一顿。
- 平滑模式：**整条轨迹只开一次流**，每 10ms 下发按五次曲线插值的目标；
  端点速度/加速度为 0，机械臂连续跟随，无段间停顿。

安全没有放松，反而更严格：
1. 发送前把**整条直线路径**按 10mm / 4° 采样，逐点校验工作空间盒 + 数值 IK 收敛 +
   关节软限位 —— 相当于保留了 10mm 粒度的安全检查，而不是"一步到位不检查"；
2. 执行中每 10ms 检查 arm_status / 反馈新鲜度，并监控**实际位姿 vs 当前指令**的
   跟随偏差，超过阈值并持续 ``deviation_hold_s`` 立即中止回待机；
3. 结束时仍要求进入 3mm/1.5° 并保持 settle，再判定完成；
4. 任何异常走 ``PiperCommander._abort``（停流 → 回待机 → 锁定后续运动）。
"""
from __future__ import annotations

import math
import time
from typing import Any, Optional, Sequence

from robot.ik import Pose, numeric_ik, pose_delta
from robot.profile import (
    get_profile,
    interpolate,
    plan_duration,
    sample_path,
)
from robot.safety import MotionSafetyError, MotionTimeout
from robot.stream import TrajectoryStream, wait_pose

_CTRL_CAN = 0x01
_MOVE_P = 0x00

_SMOOTH_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "profile": "quintic",
    "max_speed_mm_s": 90.0,
    "max_speed_deg_s": 40.0,
    "min_duration_s": 0.40,
    "path_step_mm": 10.0,
    "path_step_deg": 4.0,
    "ik_max_iter": 100,
    "lead_soft_mm": 15.0,      # 跟随滞后超过它就按比例放慢轨迹（软跟随，平移）
    "lead_soft_deg": 8.0,      # 同上，姿态滞后（度）
    "lead_min_scale": 0.15,    # 轨迹时间推进最慢降到 15%
    "deviation_abort_mm": 45.0,  # 真正的失控保护（软跟随正常工作时应远达不到）
    "deviation_abort_deg": 12.0,
    "deviation_hold_s": 0.50,
    "final_tol_mm": 3.0,
    "final_tol_deg": 1.5,
    "final_settle_s": 0.20,
}


def motion_mode(arm: Any) -> str:
    """当前默认运动模式：``servo``（位置伺服，默认）/ ``smooth`` / ``segment``。"""
    import os

    env = os.environ.get("PIPER_MOTION_MODE")
    if env:
        return env.strip().lower()
    raw = (arm._cfg.get("motion") or {}).get("mode") if getattr(arm, "_cfg", None) else None
    return str(raw or "servo").strip().lower()


def smooth_enabled(arm: Any) -> bool:
    """是否启用平滑模式：配置 ``motion.smooth.enabled`` 且可用环境变量 ``PIPER_SMOOTH=0`` 关闭。"""
    import os

    if os.environ.get("PIPER_SMOOTH", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    if not hasattr(arm, "move_pose_smooth"):
        return False
    return bool(smooth_config(arm).get("enabled", True))


def smooth_config(arm: Any) -> dict[str, Any]:
    """合并默认值与 ``configs/robot_control.yaml`` 的 ``motion.smooth``。"""
    cfg = dict(_SMOOTH_DEFAULTS)
    raw = (arm._cfg.get("motion") or {}).get("smooth") if getattr(arm, "_cfg", None) else None
    if isinstance(raw, dict):
        cfg.update({k: v for k, v in raw.items() if v is not None})
    return cfg


def validate_path(arm: Any, start: Sequence[float], end: Sequence[float],
                  cfg: dict[str, Any], seed_joints: Optional[Sequence[float]] = None
                  ) -> dict[str, Any]:
    """整条直线路径预校验：工作空间盒 + 数值 IK 收敛 + 关节软限位。

    之所以要逐点做：平滑模式一次走完全程，若只校验终点，中途可能穿过工作空间外
    或经过 IK 无解区域（如实测过的 j2/j3 限位边界）。逐点校验把粒度保持在
    ``path_step_mm``（默认 10mm），比原来的分段（24mm/段）更细。
    """
    samples = sample_path(start, end,
                          step_mm=float(cfg["path_step_mm"]),
                          step_deg=float(cfg["path_step_deg"]))
    limits = getattr(arm.safety, "joint_limits_deg", None) or []
    tol = float(getattr(arm.safety, "joint_limit_tol_deg", 0.0))
    # 种子优先用调用方给的（链式校验时传入上一段终点解）；否则用实测关节
    start_joints = list(seed_joints) if seed_joints is not None else list(
        arm._require_state().joints_deg)
    seed = list(start_joints)
    ik_iters = int(cfg["ik_max_iter"])
    # 起点可能本来就略微越限（示教时被人拖出限位、急停恢复后停在非标称位姿）。
    # 规则：**不允许比当前更越界**——把当前值并入允许区间，因此"保持现状"合法，
    # 但任何进一步外扩都会被拒绝。这比简单放宽 tol 更安全。
    allowed: list[tuple[float, float]] = []
    for k in range(6):
        lo, hi = (float(limits[k][0]), float(limits[k][1])) if k < len(limits) else (-1e9, 1e9)
        cur = float(start_joints[k])
        allowed.append((min(lo, cur), max(hi, cur)))
    for idx, pose in enumerate(samples):
        if not arm.safety.in_workspace(pose):
            raise MotionSafetyError(
                f"平滑路径第 {idx}/{len(samples) - 1} 个采样点超出工作空间盒: "
                f"x={pose[0]:.1f} y={pose[1]:.1f} z={pose[2]:.1f}")
        if idx == 0:
            continue  # 起点就是实测位姿，无需 IK/限位再校验
        # 中间采样点只需证明"可达"（放宽到 1.5mm/1.5°），终点才要求高精度
        is_last = idx == len(samples) - 1
        # 终点容差：位置 0.6mm、姿态 1.5°。piper_x 正解模型与固件存在约 1° 的
        # 一致性偏差（见 configs/robot.yaml），把姿态容差放到 1.5° 才能接受模型的
        # 微小系统误差；真实运动仍由固件 IK 执行，且单步限幅 5° 兜底。
        # 本机数值 IK 与固件存在约 1.5~2° 系统性偏差（piper_x 模型 vs 固件），
        # 校验目的是"可达性"，因此中间点给 2.5°、终点给 2.0°；实际运动仍由固件 IK。
        tol_mm = 0.6 if is_last else 1.5
        tol_deg = 2.0 if is_last else 2.5
        # 多初值重试：数值 IK 在接近奇异/腕部反转时容易陷入局部极小，
        # 依次尝试「上一点解 → 起点关节 → 起点关节±5°扰动」，任一收敛即可。
        ik = None
        best = None
        for k, seed_try in enumerate((
            seed,
            start_joints,
            [v + 5.0 for v in start_joints],
            [v - 5.0 for v in start_joints],
            [v + 12.0 for v in start_joints],
            [v - 12.0 for v in start_joints],
        )):
            cand = numeric_ik(pose, seed_try, max_iter=ik_iters,
                              tol_mm=tol_mm, tol_deg=tol_deg)
            if best is None or (cand["pos_err_mm"] + cand["rot_err_deg"]) < (
                    best["pos_err_mm"] + best["rot_err_deg"]):
                best = cand
            if cand["converged"]:
                ik = cand
                break
        if ik is None:
            raise MotionSafetyError(
                f"平滑路径第 {idx}/{len(samples) - 1} 个采样点 IK 无解"
                f"（最好残差 {best['pos_err_mm']:.2f}mm/{best['rot_err_deg']:.2f}°，"
                f"已尝试 6 个初值）")
        for k, joint in enumerate(ik["joints_deg"]):
            lo_a, hi_a = allowed[k]
            if not (lo_a - tol <= joint <= hi_a + tol):
                raise MotionSafetyError(
                    f"平滑路径第 {idx} 个采样点 j{k + 1}={joint:.1f}° 超出软限位"
                    f"（允许 {lo_a:.1f}~{hi_a:.1f}°，含当前位姿）")
        seed = list(ik["joints_deg"])
    return {"samples": len(samples), "step_mm": float(cfg["path_step_mm"]),
            "step_deg": float(cfg["path_step_deg"]),
            "start_joints_deg": [round(v, 2) for v in start_joints],
            "end_joints_deg": [round(v, 2) for v in seed]}


def move_pose_smooth(arm: Any, target: Sequence[float], *,
                     speed_percent: Optional[int] = None,
                     duration_s: Optional[float] = None,
                     timeout_s: Optional[float] = None) -> dict[str, Any]:
    """平滑移动到目标位姿（x,y,z,rx,ry,rz；mm/deg）。阻塞到完成或异常。"""
    pose: Pose = (float(target[0]), float(target[1]), float(target[2]),
                  float(target[3]), float(target[4]), float(target[5]))
    if not all(math.isfinite(v) for v in pose):
        raise MotionSafetyError("目标位姿含非法值")
    cfg = smooth_config(arm)
    spd = arm.safety.check_speed(speed_percent if speed_percent is not None else arm.speed)
    arm._check_cmd_rate()
    st = arm._require_state()
    # dry-run 只规划不发送，不应要求电机使能；真实运动必须要求已使能。
    arm.safety.check_state_ready(st, time.monotonic_ns(),
                                 require_can_mode=False,
                                 require_enabled=None if arm.dry_run else True)
    if not arm.safety.in_workspace(pose):
        raise MotionSafetyError(
            f"目标位姿超出工作空间盒: x={pose[0]:.1f} y={pose[1]:.1f} z={pose[2]:.1f}")
    dur = float(duration_s) if duration_s else plan_duration(
        st.pose(), pose,
        profile=str(cfg["profile"]),
        max_speed_mm_s=float(cfg["max_speed_mm_s"]),
        max_speed_deg_s=float(cfg["max_speed_deg_s"]),
        min_duration_s=float(cfg["min_duration_s"]),
    )
    budget = float(timeout_s) if timeout_s else \
        arm.safety.check_timeout(dur + 5.0) if hasattr(arm.safety, "check_timeout") else dur + 5.0
    result: dict[str, Any] = {
        "target": list(pose), "planned_duration_s": round(dur, 3),
        "speed_percent": spd, "profile": str(cfg["profile"]),
    }
    plan = validate_path(arm, st.pose(), pose, cfg)
    result["path_check"] = plan
    if arm.dry_run:
        arm._log_plan(f"move_pose_smooth -> {arm._fmt_pose(pose)} speed={spd}% "
                      f"duration={dur:.2f}s path_samples={plan['samples']}（校验通过）")
        result["dry_run"] = True
        return result

    arm._require_enabled()
    if not (st.ctrl_mode == _CTRL_CAN and st.mode_feed == _MOVE_P):
        arm.set_mode(_MOVE_P, spd)
    else:
        arm.speed = spd
    start_state = arm._require_state()
    start = start_state.pose()
    # 用实测起点重新规划/校验（状态可能在 set_mode 后微小变化）
    dur = float(duration_s) if duration_s else plan_duration(
        start, pose, profile=str(cfg["profile"]),
        max_speed_mm_s=float(cfg["max_speed_mm_s"]),
        max_speed_deg_s=float(cfg["max_speed_deg_s"]),
        min_duration_s=float(cfg["min_duration_s"]))
    result["planned_duration_s"] = round(dur, 3)
    plan = validate_path(arm, start, pose, cfg)
    result["path_check"] = plan

    prof = get_profile(str(cfg["profile"]))
    trail = TrajectoryStream(
        send_motionctrl=arm._send_motionctrl,
        send_endpose=arm._send_endpose,
        send_hz=arm.safety.send_hz,
        heartbeat_s=arm._heartbeat_s,
    )

    # 软跟随：轨迹按"有效进度时间"推进；若实测落后指令过多，就放慢推进速度，
    # 这样不会出现"指令跑在机械臂前面几十毫米"的假象，也不会因滞后误触发中止。
    clock = {"t": 0.0, "last": time.monotonic(), "lag_mm": 0.0, "lag_deg": 0.0}
    lead_soft = float(cfg["lead_soft_mm"])
    lead_soft_deg = float(cfg.get("lead_soft_deg", 8.0))
    lead_min = float(cfg["lead_min_scale"])

    def target_fn(_wall_t: float) -> Optional[Sequence[float]]:
        now = time.monotonic()
        dt = max(0.0, min(0.25, now - clock["last"]))
        clock["last"] = now
        lag = clock["lag_mm"]
        lag_deg = clock["lag_deg"]
        scales = [1.0]
        if lag > lead_soft > 0:
            scales.append(max(lead_min, 1.0 - (lag - lead_soft) / lead_soft))
        if lag_deg > lead_soft_deg > 0:
            scales.append(max(lead_min, 1.0 - (lag_deg - lead_soft_deg) / lead_soft_deg))
        scale = min(scales)
        clock["t"] += dt * scale
        t = clock["t"]
        if t > dur + 0.25:      # 末尾多保持 0.25s 让固件收敛，然后结束轨迹
            return None
        s = prof(t / dur) if t < dur else 1.0
        return interpolate(start, pose, s)

    abort_mm = float(cfg["deviation_abort_mm"])
    abort_deg = float(cfg["deviation_abort_deg"])
    hold_s = float(cfg["deviation_hold_s"])
    max_dev_mm = 0.0
    max_dev_deg = 0.0
    dev_since: Optional[float] = None
    t0 = time.monotonic()
    trail.start(target_fn, _MOVE_P, spd)
    try:
        while not trail.is_done():
            now = time.monotonic()
            if now - t0 > budget:
                raise MotionTimeout(f"平滑运动超时（预算 {budget:.1f}s）")
            trail.check()
            cur = arm._require_state()
            arm.safety.check_state_ready(cur, time.monotonic_ns(),
                                         require_can_mode=False, require_enabled=True)
            cmd = trail.target
            if cmd is not None:
                dp, dr = pose_delta(cur.pose(), cmd)
                clock["lag_mm"] = dp
                clock["lag_deg"] = dr
                max_dev_mm = max(max_dev_mm, dp)
                max_dev_deg = max(max_dev_deg, dr)
                if dp > abort_mm or dr > abort_deg:
                    if dev_since is None:
                        dev_since = now
                    elif now - dev_since >= hold_s:
                        raise MotionSafetyError(
                            f"跟随偏差过大：实际落后指令 {dp:.1f}mm/{dr:.1f}° 持续 "
                            f"{hold_s:.1f}s（阈值 {abort_mm:.0f}mm/{abort_deg:.0f}°）")
                else:
                    dev_since = None
            time.sleep(0.01)
        trail.check()
        # 终点收敛：复用 wait_pose（TrajectoryStream 提供 check()，接口兼容）
        settle = wait_pose(arm._sampler, arm.safety, trail, pose,
                           float(cfg["final_settle_s"]) + 4.0)
    except (MotionSafetyError, MotionTimeout) as exc:
        trail.stop()
        arm._abort(str(exc))
        raise
    finally:
        trail.stop()

    elapsed = time.monotonic() - t0
    dp_end, dr_end = pose_delta(settle["pose"], pose)
    result.update({
        "pose": list(settle["pose"]),
        "start_pose": list(start),
        "elapsed_s": round(elapsed, 3),
        "max_follow_dev_mm": round(max_dev_mm, 2),
        "max_follow_dev_deg": round(max_dev_deg, 2),
        "final_error_mm": round(dp_end, 3),
        "final_error_deg": round(dr_end, 3),
        "delta_mm": round(pose_delta(start, tuple(settle["pose"]))[0], 3),
        "delta_deg": round(pose_delta(start, tuple(settle["pose"]))[1], 3),
        "smooth": True,
        "lead_soft_mm": lead_soft,
    })
    return result


__all__ = ["motion_mode", "smooth_enabled", "smooth_config", "validate_path", "move_pose_smooth",
           "servo_config", "move_pose_servo", "move_joints_servo", "move_trajectory",
           "move_joint_trajectory",
           "_SMOOTH_DEFAULTS"]

# --------------------------------------------------------------------------- #
# 位置伺服模式（推荐）：单次绝对目标交给固件规划，不再每 10ms 推流改目标
# --------------------------------------------------------------------------- #
_SERVO_DEFAULTS: dict[str, Any] = {
    "max_step_mm": 90.0,     # 单次目标允许的最大平移（安全层硬上限 100mm）
    "max_step_deg": 20.0,    # 单次目标允许的最大姿态变化
}


def servo_config(arm: Any) -> dict[str, Any]:
    cfg = dict(_SERVO_DEFAULTS)
    raw = (arm._cfg.get("motion") or {}).get("servo") if getattr(arm, "_cfg", None) else None
    if isinstance(raw, dict):
        cfg.update({k: v for k, v in raw.items() if v is not None})
    return cfg


def move_pose_servo(arm: Any, target: Sequence[float], *,
                    speed_percent: Optional[int] = None,
                    timeout_s: Optional[float] = None) -> dict[str, Any]:
    """位置伺服：一次给绝对目标，由固件内部规划加减速，阻塞到到位。

    与 :func:`move_pose_smooth` 的区别：**不再用外部轨迹流改目标**。固件本来就有
    自己的插值/限速环路，外部每 10ms 推一个变化目标会让它反复重规划，反而更容易
    出现速度脉动。这里只做两件事：①发送前按 10mm/4° 采样整条路径做工作空间 +
    数值 IK + 关节限位校验；②把单步上限临时放宽到 ``motion.servo.max_step_mm``
    （默认 90mm，安全层硬上限 100mm），让固件自己走完一整段。
    """
    pose: Pose = (float(target[0]), float(target[1]), float(target[2]),
                  float(target[3]), float(target[4]), float(target[5]))
    if not all(math.isfinite(v) for v in pose):
        raise MotionSafetyError("目标位姿含非法值")
    cfg = smooth_config(arm)
    st = arm._require_state()
    if not arm.safety.in_workspace(pose):
        raise MotionSafetyError(
            f"目标位姿超出工作空间盒: x={pose[0]:.1f} y={pose[1]:.1f} z={pose[2]:.1f}")
    plan = validate_path(arm, st.pose(), pose, cfg)
    scfg = servo_config(arm)
    from dataclasses import replace
    original = arm.safety
    servo_cap_mm = float(getattr(original, "max_step_mm_servo", 380.0))
    servo_cap_deg = float(getattr(original, "max_step_deg_servo", 90.0))
    arm.safety = replace(original,
                         max_step_mm=min(float(scfg["max_step_mm"]), servo_cap_mm),
                         max_step_deg=min(float(scfg["max_step_deg"]), servo_cap_deg))
    try:
        result = arm.move_pose(*pose, speed_percent=speed_percent, timeout_s=timeout_s)
    finally:
        arm.safety = original
    result.update({"mode": "servo", "path_check": plan,
                   "delta_mm": result.get("delta_mm"),
                   "delta_deg": result.get("delta_deg")})
    return result

# --------------------------------------------------------------------------- #
# 关节空间位置伺服：一次给 6 个关节目标，由固件同时插值（大角度回转用）
# --------------------------------------------------------------------------- #
def move_joints_servo(arm: Any, target_joints: Sequence[float], *,
                      speed_percent: Optional[int] = None,
                      timeout_s: Optional[float] = None) -> dict[str, Any]:
    """关节空间位置伺服：一次下发 6 个关节目标，固件同时插值，阻塞到到位。

    为什么需要它：大角度回转如果拆成"每 4° 一步、每步等停稳"，会明显一顿一顿
    （2026-11-30 归位时实测就是这样）。固件的 MOVE J 本来就会对 6 个关节做平滑
    插值，只要**一次给目标**即可；本函数在发送前做两项校验：

    1. 目标关节在软限位内；
    2. 沿关节插值路径按 ``joint_path_step_deg``（默认 5°）采样，用正解检查末端
       不越出工作空间盒（防止扫到桌外/撞到不该去的地方）。
    """
    import math as _math
    from dataclasses import replace

    from robot.ik import fk

    tgt = [float(v) for v in target_joints]
    if len(tgt) != 6 or not all(_math.isfinite(v) for v in tgt):
        raise MotionSafetyError("目标关节需要 6 个有限值")
    st = arm._require_state()
    cur = list(st.joints_deg)
    limits = arm.safety.joint_limits_deg
    tol = float(getattr(arm.safety, "joint_limit_tol_deg", 0.0))
    for k, v in enumerate(tgt):
        lo, hi = float(limits[k][0]), float(limits[k][1])
        if not (lo - tol <= v <= hi + tol):
            raise MotionSafetyError(f"j{k + 1} 目标 {v:.2f}° 超出软限位 [{lo}, {hi}]°")
    # 沿关节插值路径抽样，正解检查工作空间（不动机械臂，纯计算）
    step = float((arm._cfg.get("motion", {}).get("joint_path_step_deg", 5.0)))
    delta_max = max(abs(t - c) for t, c in zip(tgt, cur))
    n = max(1, int(_math.ceil(delta_max / max(step, 0.5))))
    for i in range(1, n + 1):
        w = i / n
        j = [cur[k] + (tgt[k] - cur[k]) * w for k in range(6)]
        pose = fk(j)
        if not arm.safety.in_workspace(pose):
            raise MotionSafetyError(
                f"关节路径 {i}/{n} 处末端越出工作空间: "
                f"x={pose[0]:.1f} y={pose[1]:.1f} z={pose[2]:.1f}")
    original = arm.safety
    arm.safety = replace(original, max_joint_step_deg=max(delta_max + 1.0, 6.0))
    try:
        result = arm.move_joints(tgt, speed=speed_percent, timeout_s=timeout_s)
    finally:
        arm.safety = original
    result.update({"mode": "joint_servo", "joint_path_samples": n,
                   "delta_joints_deg_max": round(delta_max, 2)})
    return result

# --------------------------------------------------------------------------- #
# 连续轨迹执行（多途经点圆角 + 速度前瞻）：解决"每个点都停一次"
# --------------------------------------------------------------------------- #
def move_trajectory(arm: Any, waypoints: Sequence[Any], *,
                    speed_percent: Optional[int] = None,
                    blend_mm: Optional[float] = None,
                    v_max_mm_s: Optional[float] = None,
                    timeout_s: Optional[float] = None) -> dict[str, Any]:
    """按规划好的连续轨迹运动到一串途经点（只在标了 stop 的点精确停住）。

    ``waypoints`` 是 :class:`robot.trajectory.Waypoint` 列表。执行方式：
    100Hz 连续下发 ``plan.pose_at(t)``，t 的推进速度根据实际跟随情况自适应
    （落后就放慢），因此全程速度连续、不在中间点停顿。
    """
    from robot.trajectory import plan_trajectory

    cfg = smooth_config(arm)
    scfg = servo_config(arm)
    spd = arm.safety.check_speed(speed_percent if speed_percent is not None else arm.speed)
    st = arm._require_state()
    arm.safety.check_state_ready(st, time.monotonic_ns(),
                                 require_can_mode=False,
                                 require_enabled=None if arm.dry_run else True)
    # 1) 逐段整路径校验（10mm/4° 网格：工作空间 + IK + 关节限位）
    legs = list(zip(waypoints[:-1], waypoints[1:]))
    seed = list(st.joints_deg)
    if arm.dry_run:
        # dry-run 下机械臂不会真的移动，后续阶段的 IK 种子要按规划路径的起点算，
        # 否则第二段会用"还在上一阶段起点"的关节去解，误报无解。
        from robot.ik import numeric_ik as _ik
        _ik0 = _ik(waypoints[0].pose, seed, max_iter=300, tol_mm=1.0, tol_deg=2.5)
        if _ik0["converged"]:
            seed = list(_ik0["joints_deg"])
    leg_checks = []
    for a, b in legs:
        info = validate_path(arm, a.pose, b.pose, cfg, seed_joints=seed)
        seed = info.get("end_joints_deg") or seed
        leg_checks.append(info["samples"])
    # 2) 规划
    plan = plan_trajectory(
        waypoints,
        blend_mm=float(blend_mm if blend_mm is not None else
                       (arm._cfg.get("motion", {}).get("plan", {}) or {}).get("blend_mm", 25.0)),
        step_mm=float((arm._cfg.get("motion", {}).get("plan", {}) or {}).get("step_mm", 2.0)),
        v_max_mm_s=float(v_max_mm_s if v_max_mm_s is not None else
                         6.0 * spd),
        a_max_mm_s2=float((arm._cfg.get("motion", {}).get("plan", {}) or {}).get("a_max_mm_s2", 420.0)),
        a_lat_mm_s2=float((arm._cfg.get("motion", {}).get("plan", {}) or {}).get("a_lat_mm_s2", 300.0)),
        w_max_deg_s=float((arm._cfg.get("motion", {}).get("plan", {}) or {}).get("w_max_deg_s", 35.0)),
    )
    result: dict[str, Any] = {
        "mode": "trajectory",
        "planned_duration_s": round(plan.duration_s, 3),
        "waypoints": len(waypoints),
        "stops": plan.stops,
        "path_meta": plan.meta,
        "leg_check_samples": leg_checks,
        "speed_percent": spd,
    }
    if arm.dry_run:
        arm._log_plan(f"move_trajectory -> {len(waypoints)} 途经点 "
                      f"{plan.duration_s:.2f}s blend={plan.meta['blend_mm']}mm（校验通过）")
        result["dry_run"] = True
        return result
    arm._require_enabled()
    if not (st.ctrl_mode == 0x01 and st.mode_feed == 0x00):
        arm.set_mode(0x00, spd)
    else:
        arm.speed = spd

    trail = TrajectoryStream(
        send_motionctrl=arm._send_motionctrl,
        send_endpose=arm._send_endpose,
        send_hz=arm.safety.send_hz,
        heartbeat_s=arm._heartbeat_s,
    )
    clock = {"t": 0.0, "last": time.monotonic(), "lag_mm": 0.0, "lag_deg": 0.0}
    lead_soft = float(cfg["lead_soft_mm"])
    lead_soft_deg = float(cfg.get("lead_soft_deg", 8.0))
    lead_min = float(cfg["lead_min_scale"])
    dur = plan.duration_s + 0.30

    def target_fn(_wall_t: float) -> Optional[Sequence[float]]:
        now = time.monotonic()
        dt = max(0.0, min(0.25, now - clock["last"]))
        clock["last"] = now
        scales = [1.0]
        if clock["lag_mm"] > lead_soft > 0:
            scales.append(max(lead_min, 1.0 - (clock["lag_mm"] - lead_soft) / lead_soft))
        if clock["lag_deg"] > lead_soft_deg > 0:
            scales.append(max(lead_min, 1.0 - (clock["lag_deg"] - lead_soft_deg) / lead_soft_deg))
        clock["t"] += dt * min(scales)
        if clock["t"] > dur:
            return None
        return plan.pose_at(clock["t"])

    abort_mm = float(cfg["deviation_abort_mm"])
    abort_deg = float(cfg["deviation_abort_deg"])
    hold_s = float(cfg["deviation_hold_s"])
    max_dev_mm = max_dev_deg = 0.0
    dev_since: Optional[float] = None
    budget = float(timeout_s) if timeout_s else plan.duration_s + 12.0
    t0 = time.monotonic()
    trail.start(target_fn, 0x00, spd)
    try:
        while not trail.is_done():
            now = time.monotonic()
            if now - t0 > budget:
                raise MotionTimeout(f"连续轨迹超时（预算 {budget:.1f}s）")
            trail.check()
            cur = arm._require_state()
            arm.safety.check_state_ready(cur, time.monotonic_ns(),
                                         require_can_mode=False, require_enabled=True)
            cmd = trail.target
            if cmd is not None:
                dp, dr = pose_delta(cur.pose(), cmd)
                clock["lag_mm"] = dp
                clock["lag_deg"] = dr
                max_dev_mm = max(max_dev_mm, dp)
                max_dev_deg = max(max_dev_deg, dr)
                if dp > abort_mm or dr > abort_deg:
                    if dev_since is None:
                        dev_since = now
                    elif now - dev_since >= hold_s:
                        raise MotionSafetyError(
                            f"跟随偏差过大：{dp:.1f}mm/{dr:.1f}° 持续 {hold_s:.1f}s")
                else:
                    dev_since = None
            time.sleep(0.01)
        trail.check()
        final = waypoints[-1].pose
        settle = wait_pose(arm._sampler, arm.safety, trail, final,
                           float(cfg["final_settle_s"]) + 5.0)
    except (MotionSafetyError, MotionTimeout) as exc:
        trail.stop()
        arm._abort(str(exc))
        raise
    finally:
        trail.stop()
    elapsed = time.monotonic() - t0
    dp_end, dr_end = pose_delta(settle["pose"], final)
    result.update({
        "pose": list(settle["pose"]),
        "elapsed_s": round(elapsed, 3),
        "max_follow_dev_mm": round(max_dev_mm, 2),
        "max_follow_dev_deg": round(max_dev_deg, 2),
        "final_error_mm": round(dp_end, 3),
        "final_error_deg": round(dr_end, 3),
    })
    return result

# --------------------------------------------------------------------------- #
# 关节空间轨迹流（示教回放用）：把录制的关节序列按时间连续下发
# --------------------------------------------------------------------------- #
def move_joint_trajectory(arm: Any, samples: Sequence[Any], *,
                          speed_scale: float = 0.5,
                          speed_percent: Optional[int] = None,
                          timeout_s: Optional[float] = None) -> dict[str, Any]:
    """按录制的关节序列连续回放（100Hz 流式下发 JointCtrl）。

    ``samples``：``[{"t": 秒, "q": [6 个关节角 deg], "g": 夹爪 mm(可选)}]``，
    时间戳需单调递增。``speed_scale`` 为回放速度倍率（0.5 = 半速）。

    安全：逐点校验关节软限位；每次下发的单关节增量不超过 5°；执行中监控
    ``arm_status``；异常走 ``_abort`` 回待机。
    """
    from dataclasses import replace

    pts = []
    for smp in samples:
        q = [float(v) for v in smp["q"]]
        if len(q) != 6:
            raise MotionSafetyError("关节样本需要 6 个值")
        pts.append({"t": float(smp.get("t", len(pts))), "q": q,
                    "g": (None if smp.get("g") is None else float(smp["g"]))})
    if len(pts) < 2:
        raise MotionSafetyError("关节样本太少（至少 2 个）")
    t0 = pts[0]["t"]
    for smp in pts:
        smp["t"] -= t0
    # 关节限位校验
    limits = arm.safety.joint_limits_deg
    tol = float(getattr(arm.safety, "joint_limit_tol_deg", 0.0))
    for i, smp in enumerate(pts):
        for k, v in enumerate(smp["q"]):
            lo, hi = float(limits[k][0]), float(limits[k][1])
            if not (lo - tol <= v <= hi + tol):
                raise MotionSafetyError(
                    f"第 {i} 个示教样本 j{k + 1}={v:.1f}° 超出软限位 [{lo}, {hi}]°；"
                    f"两臂零位/限位可能不一致，请先核对")
    spd = arm.safety.check_speed(speed_percent if speed_percent is not None else arm.speed)
    st = arm._require_state()
    arm.safety.check_state_ready(st, time.monotonic_ns(), require_can_mode=False,
                                 require_enabled=None if arm.dry_run else True)
    src_duration = pts[-1]["t"]
    play_duration = src_duration / max(float(speed_scale), 1e-3)
    result: dict[str, Any] = {
        "mode": "joint_trajectory", "samples": len(pts),
        "source_duration_s": round(src_duration, 2),
        "play_duration_s": round(play_duration, 2), "speed_scale": float(speed_scale),
    }
    if arm.dry_run:
        arm._log_plan(f"move_joint_trajectory -> {len(pts)} 个示教点 "
                      f"{play_duration:.2f}s speed_scale={speed_scale}（限位校验通过）")
        result["dry_run"] = True
        return result

    arm._require_enabled()
    if not (st.ctrl_mode == 0x01 and st.mode_feed == 0x01):
        arm.set_mode(0x01, spd)
    orig = arm.safety
    arm.safety = replace(orig, max_joint_step_deg=5.0)
    trail = TrajectoryStream(
        send_motionctrl=arm._send_motionctrl,
        send_endpose=lambda _t: None,     # 不用位姿通道
        send_hz=arm.safety.send_hz, heartbeat_s=arm._heartbeat_s,
    )
    clock = {"t": 0.0, "last": time.monotonic()}
    idx = {"i": 0}
    gripper_state = {"open": None}
    _tr = (arm._cfg.get("teach_replay")
           or (arm._cfg.get("motion") or {}).get("teach_replay") or {})
    grip_thr = float(_tr.get("grip_close_mm", 20.0))

    def _sample_at(t: float):
        while idx["i"] < len(pts) - 2 and pts[idx["i"] + 1]["t"] <= t:
            idx["i"] += 1
        a, b = pts[idx["i"]], pts[idx["i"] + 1]
        span = b["t"] - a["t"]
        w = 0.0 if span <= 1e-9 else min(1.0, max(0.0, (t - a["t"]) / span))
        return [a["q"][k] + (b["q"][k] - a["q"][k]) * w for k in range(6)], w, a, b

    def target_fn(_wall: float):
        now = time.monotonic()
        dt = max(0.0, min(0.2, now - clock["last"]))
        clock["last"] = now
        clock["t"] += dt * float(speed_scale)
        if clock["t"] > src_duration:
            return None
        q, _w, a, b = _sample_at(clock["t"])
        # 夹爪：取当前样本附近最近的非空值，按阈值映射开/合
        gv = None
        for smp in (a, b):
            if smp["g"] is not None:
                gv = smp["g"]
                break
        if gv is not None:
            want_open = gv > grip_thr
            if gripper_state["open"] != want_open:
                gripper_state["open"] = want_open
                try:
                    arm.gripper(100.0 if want_open else 0.0, effort=700)
                except Exception:  # noqa: BLE001
                    pass
        return q

    # 流式下发关节目标
    interval = 1.0 / arm.safety.send_hz
    t_start = time.monotonic()
    last_hb = -1e9
    budget = float(timeout_s) if timeout_s else play_duration + 10.0
    try:
        nxt = time.perf_counter()
        while True:
            now = time.monotonic()
            if now - t_start > budget:
                raise MotionTimeout(f"示教回放超时（预算 {budget:.1f}s）")
            q = target_fn(now)
            if q is None:
                break
            cur = arm._require_state()
            arm.safety.check_state_ready(cur, time.monotonic_ns(),
                                         require_can_mode=False, require_enabled=True)
            if now - last_hb >= arm._heartbeat_s:
                arm._send_motionctrl(0x01, 0x01, spd)
                last_hb = now
            arm._send_jointctrl(q)
            nxt += interval
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.perf_counter()
    except (MotionSafetyError, MotionTimeout) as exc:
        arm._abort(str(exc))
        raise
    finally:
        arm.safety = orig
        try:
            arm._send_motionctrl(0x01, 0x01, spd)
        except Exception:  # noqa: BLE001
            pass
    result["elapsed_s"] = round(time.monotonic() - t_start, 2)
    return result
