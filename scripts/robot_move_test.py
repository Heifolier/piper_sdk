#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段2/3/4 分步真机运动测试（默认 dry-run，必须显式授权才动）。

阶段（严格按顺序，任一步异常立即回待机并终止后续）：
    阶段2 使能 + 零位移保持：EnablePiper() → 立刻 EndPoseCtrl(当前位姿)，速度 5%，
          判据：前后位姿差 <2mm/1°、arm_status 保持 NORMAL。
    阶段3 微小步进（速度 10%）：单轴 ±5mm / 绕轴 ±2° / 关节 j4 ±2° / 俯视候选位姿，
          每次运动后**回到起始位姿**；判据：到位误差 <2mm/1°、回位误差 <2mm/1°。
    阶段4 夹爪空载开合：全开 70mm → 全闭 0mm → 半开 35mm，记录实际行程与力矩反馈，
          给出「是否夹住」的判定建议（反馈角度差 / effort）。

用法::

    # 默认 dry-run：只读连接，打印将要发送的指令并做发送前安全校验（不发送）
    python3 scripts/robot_move_test.py

    # 真机执行（必须有现场人员在旁确认）
    python3 scripts/robot_move_test.py --execute --i-understand

数据记录：``debug/robot_motion/move_test_<时间戳>.json``
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from robot import MotionSafetyError, MotionTimeout, PiperCommander, recover_joint_limits  # noqa: E402
from robot.ik import Pose, pose_delta  # noqa: E402
from robot.safety import SafetyLimits  # noqa: E402

_SPEED_HARD_CAP = 10  # lead 要求：阶段3 速度 ≤10%


def _fmt_pose(pose: Pose) -> str:
    return ("({:9.3f}, {:9.3f}, {:9.3f} | {:9.3f}, {:9.3f}, {:9.3f})".format(*pose))


def _record_move(arm: PiperCommander, start_pose: Pose, target: Pose, label: str,
                 speed: int, timeout_s: float) -> dict[str, Any]:
    """移动到目标 → 记录到位误差/耗时 → 回起始位姿 → 记录回位误差。"""
    t0 = time.monotonic()
    out = arm.move_pose(*target, speed_percent=speed, timeout_s=timeout_s)
    out_s = time.monotonic() - t0
    err_mm, err_deg = pose_delta(tuple(out["pose"]), target)
    time.sleep(0.3)  # 指令频率限制：两次独立运动 API 最小间隔 0.2s
    t1 = time.monotonic()
    back = arm.move_pose(*start_pose, speed_percent=speed, timeout_s=timeout_s)
    back_s = time.monotonic() - t1
    home_mm, home_deg = pose_delta(tuple(back["pose"]), start_pose)
    rec = {
        "label": label, "target": list(target),
        "reached": list(out["pose"]),
        "tracking_error_mm": err_mm, "tracking_error_deg": err_deg,
        "out_elapsed_s": out_s,
        "home_error_mm": home_mm, "home_error_deg": home_deg,
        "back_elapsed_s": back_s,
        "ok": err_mm < 2.0 and err_deg < 1.0 and home_mm < 2.0 and home_deg < 1.0,
    }
    print(f"  [{label}] -> {_fmt_pose(tuple(out['pose']))}  "
          f"到位误差 {err_mm:6.3f}mm/{err_deg:5.2f}° 耗时 {out_s:5.2f}s | "
          f"回位误差 {home_mm:6.3f}mm/{home_deg:5.2f}° 耗时 {back_s:5.2f}s "
          f"{'OK' if rec['ok'] else 'FAIL'}")
    return rec


def _ensure_ready(arm: PiperCommander, cfg: dict[str, Any]) -> bool:
    """确保「关节在限位内 + 电机使能 + arm_status NORMAL」；需要时先做 MOVE J 限位恢复。"""
    st = arm.read_state()
    if st is None:
        print("[准备] FAIL：无状态反馈")
        return False
    limits = SafetyLimits.from_dict(cfg)
    outside = [i + 1 for i, (j, (lo, hi)) in
               enumerate(zip(st.joints_deg, limits.joint_limits_deg)) if not (lo <= j <= hi)]
    if st.arm_status != 0 or outside or not st.enabled:
        print(f"[准备] arm_status=0x{st.arm_status:02X} 越界关节={outside} enabled={st.enabled}"
              f" → MOVE J 关节限位恢复")
        rec = recover_joint_limits(arm, speed=5, timeout_s=10.0)
        print(f"[准备] 恢复完成: 关节 {['%.3f' % v for v in rec['joints_after']]}，"
              f"最大变化 {rec['max_delta_deg']:.2f}°/{rec['elapsed_s']:.2f}s")
        st = arm.read_state()
        if st is None or st.arm_status != 0:
            print("[准备] FAIL：恢复后仍异常")
            return False
    if not st.enabled:
        en = arm.enable()
        print(f"[准备] EnablePiper() 完成，耗时 {en.get('elapsed_s', 0):.3f}s")
    return True


def _stage2(arm: PiperCommander, cfg: dict[str, Any], data: dict[str, Any]) -> bool:
    """阶段2：使能 + 零位移保持。"""
    speed = min(int(cfg["speed"].get("stage2_percent", 5)), _SPEED_HARD_CAP)
    hold_s = float(cfg.get("timeout", {}).get("stage2_hold_s", 1.5))
    st0 = arm.read_state()
    if st0 is None:
        print("[阶段2] FAIL：无状态反馈")
        return False
    limits = SafetyLimits.from_dict(cfg)
    outside = [i + 1 for i, (j, (lo, hi)) in
               enumerate(zip(st0.joints_deg, limits.joint_limits_deg)) if not (lo <= j <= hi)]
    if st0.arm_status != 0 or outside or not st0.enabled:
        # 示教模式拖出限位/残留 0x04/电机未使能 → 先用 MOVE J 把越界关节推回限位内
        print(f"[阶段2] 前置恢复：arm_status=0x{st0.arm_status:02X} 越界关节={outside} "
              f"enabled={st0.enabled} → MOVE J 关节限位恢复")
        rec = recover_joint_limits(arm, speed=5, timeout_s=10.0)
        print(f"[阶段2] 恢复结果: status 0x{rec['status_before']:02X}→0x{rec['status_after']:02X}，"
              f"关节 {['%.3f' % v for v in rec['joints_after']]}，"
              f"最大变化 {rec['max_delta_deg']:.2f}°/{rec['elapsed_s']:.2f}s")
        st0 = arm.read_state()
        if st0 is None or st0.arm_status != 0:
            print("[阶段2] FAIL：恢复后仍异常，停止")
            return False
    print(f"[阶段2] 使能前: ctrl_mode=0x{st0.ctrl_mode:02X} arm_status=0x{st0.arm_status:02X} "
          f"pose={_fmt_pose(st0.pose())}")
    en = arm.enable()
    print(f"[阶段2] EnablePiper() 完成，耗时 {en.get('elapsed_s', 0):.3f}s")
    hold = arm.hold(reference=st0, seconds=hold_s, speed=speed)
    if hold.get("dry_run"):
        data["stage2"] = {"dry_run": True}
        return True
    delta_mm, delta_deg = hold["delta_mm"], hold["delta_deg"]
    ok = delta_mm < 2.0 and delta_deg < 1.0 and hold["arm_status"] == 0
    print(f"[阶段2] 零位移保持 {hold_s}s：Δpos={delta_mm:.3f}mm Δrot={delta_deg:.3f}° "
          f"arm_status=0x{hold['arm_status']:02X} ctrl_mode=0x{hold['ctrl_mode']:02X} "
          f"→ {'PASS' if ok else 'FAIL'}")
    data["stage2"] = {
        "pose_before": list(st0.pose()), "pose_after": hold["pose"],
        "delta_mm": delta_mm, "delta_deg": delta_deg,
        "ctrl_mode": hold["ctrl_mode"], "arm_status": hold["arm_status"],
        "hold_s": hold_s, "speed_percent": speed, "ok": ok,
    }
    return ok


def _stage3(arm: PiperCommander, cfg: dict[str, Any],
            data: dict[str, Any]) -> bool:
    """阶段3：微小步进 + 回原位；含关节 ±2° 与俯视候选位姿。"""
    speed = min(int(cfg["speed"].get("stage3_percent", 10)), _SPEED_HARD_CAP)
    timeout_s = float(cfg.get("timeout", {}).get("default_s", 20.0))
    if not _ensure_ready(arm, cfg):
        return False
    st = arm.read_state()
    if st is None:
        print("[阶段3] FAIL：无状态反馈")
        return False
    origin = st.pose()
    x, y, z, rx, ry, rz = origin
    print(f"[阶段3] 起始位姿 {_fmt_pose(origin)}，速度 {speed}%，超时 {timeout_s}s")
    moves: list[dict[str, Any]] = []
    plan: list[tuple[str, Pose]] = [
        ("平移 x +5mm", (x + 5.0, y, z, rx, ry, rz)),
        ("平移 x -5mm", (x - 5.0, y, z, rx, ry, rz)),
        ("绕 X +2°", (x, y, z, rx + 2.0, ry, rz)),
        ("绕 X -2°", (x, y, z, rx - 2.0, ry, rz)),
        ("俯视候选: 绕 X +2°", (x, y, z, rx + 2.0, ry, rz)),
        ("俯视候选: 绕 Y +2°", (x, y, z, rx, ry + 2.0, rz)),
        ("俯视候选: 绕 Z +2°", (x, y, z, rx, ry, rz + 2.0)),
        ("俯视候选: Z +20mm", (x, y, z + 20.0, rx, ry, rz)),
    ]
    for label, target in plan:
        rec = _record_move(arm, origin, target, label, speed, timeout_s)
        moves.append(rec)
        time.sleep(0.3)  # 指令频率限制 + 现场观察窗口
        if not rec["ok"]:
            print(f"[阶段3] FAIL：{label} 误差超阈值，停止后续运动")
            data["stage3"] = {"origin_pose": list(origin), "moves": moves, "ok": False}
            return False

    # 关节 j4 +2°（MOVE J）→ 回起始关节角（MOVE J），再校验位姿已回原位
    j0 = tuple(st.joints_deg)
    jt = list(j0)
    jt[3] += 2.0
    print(f"[阶段3] 关节 j4 +2°: {j0[3]:.3f}° -> {jt[3]:.3f}°（MOVE J，速度 {speed}%）")
    t0 = time.monotonic()
    out = arm.move_joints(jt, speed=speed, timeout_s=timeout_s)
    out_s = time.monotonic() - t0
    j_err = max(abs(a - b) for a, b in zip(out["joints_deg"], jt))
    time.sleep(0.3)
    back = arm.move_joints(j0, speed=speed, timeout_s=timeout_s)
    j_home = max(abs(a - b) for a, b in zip(back["joints_deg"], j0))
    pose_home_mm, pose_home_deg = pose_delta(tuple(back["pose"]), origin)
    j_ok = j_err < 0.5 and j_home < 0.5 and pose_home_mm < 2.0 and pose_home_deg < 1.0
    print(f"  [j4 +2°] 到位误差 {j_err:.3f}° 耗时 {out_s:.2f}s | 回位误差 {j_home:.3f}° "
          f"位姿回位 {pose_home_mm:.3f}mm/{pose_home_deg:.2f}° {'OK' if j_ok else 'FAIL'}")
    moves.append({"label": "关节 j4 +2°", "target_joints_deg": jt,
                  "joint_error_deg": j_err, "home_joint_error_deg": j_home,
                  "home_pose_error_mm": pose_home_mm, "home_pose_error_deg": pose_home_deg,
                  "ok": j_ok, "out_elapsed_s": out_s})
    ok = j_ok
    time.sleep(0.3)
    data["stage3"] = {"origin_pose": list(origin), "moves": moves, "ok": ok,
                      "speed_percent": speed, "timeout_s": timeout_s}
    print(f"[阶段3] {'PASS' if ok else 'FAIL'}")
    return ok


def _stage4(arm: PiperCommander, cfg: dict[str, Any], data: dict[str, Any]) -> bool:
    """阶段4：夹爪空载开合（全开 → 全闭 → 半开），记录实际行程。"""
    if not _ensure_ready(arm, cfg):
        return False
    g = cfg.get("gripper", {})
    targets = [("全开", float(g.get("open_mm", 70.0))),
               ("全闭", float(g.get("close_mm", 0.0))),
               ("半开", float(g.get("half_mm", 35.0)))]
    timeout_s = float(cfg.get("timeout", {}).get("gripper_s", 3.0))
    records: list[dict[str, Any]] = []
    for label, mm in targets:
        t0 = time.monotonic()
        rec = arm.gripper(mm, timeout_s=timeout_s)
        dt = time.monotonic() - t0
        st = arm.read_state()
        effort = st.gripper_effort if st is not None else None
        err = abs(float(rec["gripper_mm"]) - mm)
        ok = err < 3.0
        print(f"  [{label} {mm:.1f}mm] 反馈 {rec['gripper_mm']:.3f}mm "
              f"误差 {err:.3f}mm effort={effort} 耗时 {dt:.2f}s {'OK' if ok else 'FAIL'}")
        records.append({"label": label, "target_mm": mm,
                        "start_mm": rec.get("start_mm"), "final_mm": rec["gripper_mm"],
                        "error_mm": err, "effort_raw": effort, "elapsed_s": dt, "ok": ok})
        time.sleep(0.3)
    finals = [r["final_mm"] for r in records if r["final_mm"] is not None]
    travel = (max(finals) - min(finals)) if finals else 0.0
    baseline = next((r["effort_raw"] for r in records if r["label"] == "全闭"), None)
    print(f"[阶段4] 实测开合行程 = {travel:.2f}mm（{max(finals):.2f} → {min(finals):.2f}）；"
          f"空载全闭 effort={baseline}（0.001N·m）")
    ok = all(r["ok"] for r in records) and travel > 20.0
    data["stage4"] = {"records": records, "measured_travel_mm": travel,
                      "closed_effort_raw": baseline,
                      "grasp_criterion_hint": "反馈开口与目标差 >3mm 或 |effort| 明显高于空载基线 → 判定夹住",
                      "ok": ok}
    print(f"[阶段4] {'PASS' if ok else 'FAIL'}")
    return ok


def _dry_run(arm: PiperCommander, cfg: dict[str, Any]) -> int:
    """dry-run：只读连接，打印全部将发送指令并做发送前安全校验。"""
    st = arm.read_state()
    if st is None:
        print("[dry-run] 无状态反馈，无法计算目标；仅打印安全限值")
        return 1
    origin = st.pose()
    x, y, z, rx, ry, rz = origin
    spd2 = min(int(cfg["speed"].get("stage2_percent", 5)), _SPEED_HARD_CAP)
    spd3 = min(int(cfg["speed"].get("stage3_percent", 10)), _SPEED_HARD_CAP)
    print(f"[dry-run] 当前位姿 {_fmt_pose(origin)}")
    print("[dry-run] 阶段2 将发送：")
    arm.enable()
    arm.hold(reference=st, seconds=cfg.get("timeout", {}).get("stage2_hold_s", 1.5), speed=spd2)
    time.sleep(0.25)
    print("[dry-run] 阶段3 将发送：")
    for label, target in [
        ("平移 x +5mm", (x + 5.0, y, z, rx, ry, rz)),
        ("平移 x -5mm", (x - 5.0, y, z, rx, ry, rz)),
        ("绕 X +2°", (x, y, z, rx + 2.0, ry, rz)),
        ("绕 X -2°", (x, y, z, rx - 2.0, ry, rz)),
        ("俯视候选: 绕 X +2°", (x, y, z, rx + 2.0, ry, rz)),
        ("俯视候选: 绕 Y +2°", (x, y, z, rx, ry + 2.0, rz)),
        ("俯视候选: 绕 Z +2°", (x, y, z, rx, ry, rz + 2.0)),
        ("俯视候选: Z +20mm", (x, y, z + 20.0, rx, ry, rz)),
    ]:
        arm.move_pose(*target, speed_percent=spd3,
                      timeout_s=cfg.get("timeout", {}).get("default_s", 20.0))
        time.sleep(0.25)
        print(f"          ↳ 之后回原位 {_fmt_pose(origin)}")
    jt = list(st.joints_deg)
    jt[3] += 2.0
    arm.move_joints(jt, speed=spd3)
    time.sleep(0.25)
    arm.move_joints(st.joints_deg, speed=spd3)
    time.sleep(0.25)
    print("[dry-run] 阶段4 将发送：")
    arm.open_gripper()
    time.sleep(0.25)
    arm.gripper_close()
    time.sleep(0.25)
    arm.half_gripper()
    print("[dry-run] 以上指令均**未发送**；确认现场安全后加 --execute --i-understand 真机执行。")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="阶段2/3/4 机械臂分步运动测试（默认 dry-run）")
    ap.add_argument("--stage", choices=["2", "3", "4", "all"], default="all",
                    help="执行到哪个阶段（默认 all；阶段2失败则不继续）")
    ap.add_argument("--execute", action="store_true", help="真的发送运动指令")
    ap.add_argument("--i-understand", action="store_true",
                    help="确认已理解风险：现场有人、工作空间无障碍、只做小步慢速")
    ap.add_argument("--can", default="can0", help="左臂 CAN 接口（只允许 can0）")
    ap.add_argument("--config", default=str(_PROJECT_ROOT / "configs" / "robot_control.yaml"))
    ap.add_argument("--record-dir", default=str(_PROJECT_ROOT / "debug" / "robot_motion"))
    args = ap.parse_args(argv)
    if args.execute and not args.i_understand:
        print("[拒绝] 真机运动必须同时给 --execute 与 --i-understand（安全确认）", file=sys.stderr)
        return 2
    execute = bool(args.execute and args.i_understand)
    with open(args.config, "r", encoding="utf-8") as fp:
        import yaml
        cfg = yaml.safe_load(fp)
    limits = SafetyLimits.from_dict(cfg)
    arm = PiperCommander(config=args.config, can=args.can, dry_run=not execute)
    data: dict[str, Any] = {"started_at": datetime.now().isoformat(timespec="seconds"),
                            "can": args.can, "config": args.config,
                            "execute": execute, "stage_requested": args.stage}
    print("=" * 96)
    print(f"机械臂分步运动测试 | can={args.can} | {'真机执行' if execute else 'dry-run（不发送）'} | "
          f"阶段={args.stage}")
    print(f"安全限值: 工作空间 {limits.workspace_mm} 单步 ≤{limits.max_step_mm}mm/"
          f"{limits.max_step_deg}° 速度 ≤{limits.max_speed_percent}%")
    print("=" * 96)
    try:
        arm.connect()
        if not execute:
            return _dry_run(arm, cfg)
        data["state_before"] = arm.status()
        order = [2, 3, 4] if args.stage == "all" else [int(args.stage)]
        verdicts: dict[str, bool] = {}
        for stage in order:
            if stage == 2:
                ok = _stage2(arm, cfg, data)
            elif stage == 3:
                ok = _stage3(arm, cfg, data)
            else:
                ok = _stage4(arm, cfg, data)
            verdicts[f"stage{stage}"] = ok
            if not ok:
                print(f"[终止] 阶段{stage} 未通过，回待机并停止后续测试")
                arm.standby()
                break
        data["verdicts"] = verdicts
        data["all_pass"] = all(verdicts.values()) and len(verdicts) == len(order)
        print("\n" + "=" * 96)
        print("汇总：" + "  ".join(f"阶段{k[5:]}={'PASS' if v else 'FAIL'}"
                                  for k, v in verdicts.items()))
        print("=" * 96)
        return 0 if data["all_pass"] else 1
    except (MotionSafetyError, MotionTimeout) as exc:
        tail = ("安全层已拒绝该指令（未发送）。" if not execute
                else "安全层已自动回待机；请检查现场后重新评估。")
        print(f"\n[异常] {exc}\n{tail}", file=sys.stderr)
        data["error"] = f"{type(exc).__name__}: {exc}"
        return 1
    finally:
        try:
            arm.close(standby=True)
        finally:
            if execute:
                out_dir = Path(args.record_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / f"move_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[记录] 测试数据已写入 {path}")


if __name__ == "__main__":
    raise SystemExit(main())
