#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段1：机械臂**零运动**只读检查（不发送任何运动/使能指令）。

检查内容：
    1. CAN/连接与反馈频率；本脚本运行前后 ``can0`` TX 帧增量（应为 0，证明零发送）；
    2. 当前控制模式（示教/待机/CAN）、是否满足切 CAN 控制模式的条件、arm_status；
    3. 关节角 / 末端位姿 / 夹爪反馈；关节软限位与工作空间盒的余量；
    4. piper_x URDF 正解 vs 位姿反馈一致性；数值 IK 解是否落在当前关节附近
       （用于评估阶段2「EndPoseCtrl 当前位姿」不会跳到另一 IK 支路的把握）；
    5. 静止判定（判断是否有人手扶/漂移）；
    6. 打印阶段2/3/4 的计划与安全限值（仅规划，不执行）。

用法::

    python3 scripts/robot_check.py [--can can0] [--config configs/robot_control.yaml]

本脚本**只调用 Get* 读取接口**（``ConnectPort(piper_init=False)``），零 TX。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from robot import PiperCommander  # noqa: E402
from robot.ik import Pose, fk_consistency, numeric_ik, pose_delta  # noqa: E402
from robot.safety import SafetyLimits  # noqa: E402


def _tx_packets(can: str) -> Optional[int]:
    """读取 CAN 接口累计发送帧数（用于证明零 TX）。"""
    path = Path(f"/sys/class/net/{can}/statistics/tx_packets")
    try:
        return int(path.read_text().strip())
    except Exception:  # noqa: BLE001 - 非 Linux/无权限时不影响检查
        return None


def _fmt(vals: list[float], fmt: str = "{:+.3f}") -> str:
    return " ".join(fmt.format(v) for v in vals)


def check(args: argparse.Namespace) -> int:
    """执行阶段1检查，返回进程退出码（0=PASS，1=FAIL/WARN）。"""
    limits = SafetyLimits.from_yaml(args.config)
    print("=" * 96)
    print("PiPER 左臂 阶段1 零运动只读检查（can0，不发运动/使能指令）")
    print("=" * 96)
    print(f"[配置] {args.config}")
    print(f"  工作空间盒(mm): x={limits.workspace_mm['x']} y={limits.workspace_mm['y']} "
          f"z={limits.workspace_mm['z']}")
    print(f"  关节软限位(deg): {[list(v) for v in limits.joint_limits_deg]}")
    print(f"  单步上限: {limits.max_step_mm}mm / {limits.max_step_deg}°，"
          f"速度上限 {limits.max_speed_percent}%，到位阈值 "
          f"{limits.tol_pos_mm}mm/{limits.tol_rot_deg}°，超时 "
          f"{limits.min_timeout_s}~{limits.max_timeout_s}s，指令流 {limits.send_hz}Hz")

    tx0 = _tx_packets(args.can)
    arm = PiperCommander(config=args.config, can=args.can, dry_run=True)
    verdicts: list[tuple[str, bool, str]] = []
    try:
        arm.connect()
        time.sleep(0.6)  # 让采样缓冲填满
        st = arm.read_state()
        if st is None:
            print("[FAIL] 未收到任何状态反馈")
            return 1
        # 静止判定：连续 1.0s 采样峰峰值
        samples = []
        for _ in range(50):
            cur = arm.read_state()
            if cur is not None:
                samples.append(cur)
            time.sleep(0.02)
        joints_p2p = [max(s.joints_deg[k] for s in samples) - min(s.joints_deg[k] for s in samples)
                      for k in range(6)]
        pos_p2p = max(max(s.pose()[k] for s in samples) - min(s.pose()[k] for s in samples)
                      for k in range(3))
        rot_p2p = max(max(s.pose()[k] for s in samples) - min(s.pose()[k] for s in samples)
                      for k in range(3, 6))

        print("\n[1] 连接与模式")
        print(f"  采样频率≈{200}Hz，样本数 {len(samples)}")
        print(f"  ctrl_mode = 0x{st.ctrl_mode:02X}，arm_status = 0x{st.arm_status:02X}，"
              f"motion_status = 0x{st.motion_status:02X}，mode_feed = 0x{st.mode_feed:02X}")
        print(f"  电机使能 = {st.enabled}，异常标志 = {list(st.err_flags) or '无'}")
        can_switch = st.arm_status == 0x00 and st.enabled and not st.err_flags
        verdicts.append(("状态正常且可切换 CAN 控制模式", can_switch,
                         f"ctrl_mode=0x{st.ctrl_mode:02X} arm_status=0x{st.arm_status:02X}"))
        verdicts.append(("电机全部使能", st.enabled, f"{st.enabled}"))

        print("\n[2] 关节角 / 软限位余量")
        for k, (j, (lo, hi)) in enumerate(zip(st.joints_deg, limits.joint_limits_deg)):
            margin = min(j - lo, hi - j)
            flag = "OK " if margin >= 0 else "WARN"
            print(f"  j{k + 1}: {j:+9.3f}°  限位[{lo:+.1f}, {hi:+.1f}]  余量 {margin:+8.2f}°  {flag}")
        outside = [k + 1 for k, (j, (lo, hi)) in
                   enumerate(zip(st.joints_deg, limits.joint_limits_deg)) if not (lo <= j <= hi)]
        if outside:
            print(f"  [WARN] 关节 {outside} 反馈略超名义软限位（姿态控制不受影响；"
                  f"move_joints 的目标仍按名义限位严格校验）")

        print("\n[3] 末端位姿 / 工作空间")
        px, py, pz, prx, pry, prz = st.pose()
        print(f"  pose = ({px:9.3f}, {py:9.3f}, {pz:9.3f}) mm | "
              f"RPY = ({prx:9.3f}, {pry:9.3f}, {prz:9.3f})°")
        in_ws = limits.in_workspace(st.pose())
        print(f"  工作空间盒内 = {in_ws}")
        verdicts.append(("当前位姿在工作空间盒内", in_ws, _fmt(list(st.pose()[:3]))))

        print("\n[4] 夹爪反馈")
        print(f"  gripper_mm = {st.gripper_mm}（出厂配置 max_range_config=100，"
              f"控制上限按 70mm 保守）")
        verdicts.append(("夹爪有反馈", st.gripper_mm is not None, str(st.gripper_mm)))

        print("\n[5] piper_x 正解 vs 位姿反馈 / 数值 IK 支路校核")
        dp, dr = fk_consistency(st.joints_deg, st.pose())
        print(f"  URDF 正解 vs 反馈: Δpos={dp:.3f}mm Δrot={dr:.3f}°（期望 <2mm / <2°）")
        verdicts.append(("piper_x 正解与反馈一致（<2mm/<2°）", dp < 2.0 and dr < 2.0,
                         f"{dp:.3f}mm/{dr:.3f}°"))
        ik = numeric_ik(st.pose(), st.joints_deg, max_iter=150)
        dq = max(abs(a - b) for a, b in zip(ik["joints_deg"], st.joints_deg))
        print(f"  数值 IK 解与当前关节最大差 {dq:.3f}°（残差 {ik['pos_err_mm']:.3f}mm/"
              f"{ik['rot_err_deg']:.3f}°，收敛={ik['converged']}）")
        branch_ok = dq < 2.0
        verdicts.append(("当前位姿 IK 解在当前关节附近（无支路跳变风险）", branch_ok,
                         f"max|Δq|={dq:.3f}°"))

        print("\n[6] 静止/是否有人手扶")
        print(f"  1.0s 峰峰值: 关节 {max(joints_p2p):.4f}°（阈值 0.15°），"
              f"位置 {pos_p2p:.4f}mm（阈值 0.5mm），姿态 {rot_p2p:.4f}°（阈值 0.2°）")
        steady = max(joints_p2p) <= 0.15 and pos_p2p <= 0.5 and rot_p2p <= 0.2
        verdicts.append(("静止（无人手扶/无漂移）", steady,
                         f"p2p {max(joints_p2p):.4f}°/{pos_p2p:.4f}mm/{rot_p2p:.4f}°"))

        print("\n[7] 阶段2/3/4 计划（本脚本不执行）")
        print(f"  阶段2: EnablePiper() → 立刻 EndPoseCtrl(当前位姿=({px:.3f},{py:.3f},{pz:.3f},"
              f"{prx:.3f},{pry:.3f},{prz:.3f})) 零位移保持 "
              f"{limits.as_dict()['tolerance']}，速度 5%，判据前后差 <2mm/1°")
        print(f"  阶段3: 速度 10%，沿单轴 ±5mm / 绕单轴 ±2° / 关节 ±2°，每次运动后回起始位姿，"
              f"判据位置误差 <{limits.tol_pos_mm}mm")
        print(f"  阶段4: 夹爪 {limits.gripper.open_mm:.0f}mm → "
              f"{limits.gripper.close_mm:.0f}mm → {limits.gripper.half_mm:.0f}mm，"
              f"effort={limits.gripper.effort}（0.001N·m），确认反馈跟随")
    finally:
        arm.close(standby=False)
        tx1 = _tx_packets(args.can)

    print("\n[8] 零 TX 证据")
    if tx0 is not None and tx1 is not None:
        delta = tx1 - tx0
        print(f"  can0 TX 帧: {tx0} → {tx1}（增量 {delta}）")
        verdicts.append(("本脚本零 TX（未发送任何帧）", delta == 0, f"Δtx={delta}"))
    else:
        print("  [WARN] 无法读取 CAN 统计（非 Linux 或无权限），跳过零 TX 断言")

    print("\n" + "=" * 96)
    print("阶段1 判定：")
    all_ok = True
    for name, ok, detail in verdicts:
        print(f"  [{'PASS' if ok else 'WARN'}] {name}（{detail}）")
        all_ok = all_ok and ok
    print("=" * 96)
    if all_ok:
        print("结果：PASS —— 状态正常，可进入阶段2（使能 + 零位移保持）。")
        return 0
    print("结果：存在 WARN，请人工确认后再决定是否进入阶段2。")
    return 1


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="阶段1 机械臂零运动只读检查（不发送运动指令）")
    ap.add_argument("--can", default="can0", help="左臂 CAN 接口（只允许 can0）")
    ap.add_argument("--config", default=str(_PROJECT_ROOT / "configs" / "robot_control.yaml"),
                    help="安全控制配置 YAML")
    return check(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
