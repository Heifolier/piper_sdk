#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""示教录制 / 跨臂回放（同构型双臂：一臂示教、另一臂执行）。

典型用法（右臂持手柄拖动示教 → 左臂带夹爪回放）::

    # 1) 录制：右臂(can1)在示教模式下人工拖动；只读采样，不发任何帧
    python3 tools/teach_replay.py record --can can1 --out teach/grasp_demo.json

    # 2) 预演：在左臂(can0)上做限位校验，不动机械臂
    python3 tools/teach_replay.py replay --in teach/grasp_demo.json --dry-run

    # 3) 回放：左臂执行（半速）
    python3 tools/teach_replay.py replay --in teach/grasp_demo.json \
        --can can0 --speed 0.5 --execute --i-understand

设计要点：
- 录制端**只读**（teaching 模式下本来也不能下发运动），天然安全；
- 回放端走关节空间（同构型两臂关节角语义一致），逐点校验软限位；
- 手柄的握合量映射到夹爪通道：录制时按阈值记 ``g``，回放时驱动真夹爪开/合
  （阈值见 ``configs/robot_control.yaml`` 的 ``teach_replay.grip_close_mm``）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_CFG = "configs/robot_control.yaml"


# --------------------------------------------------------------------------- #
# 录制
# --------------------------------------------------------------------------- #
def record(can: str, out: str, hz: float, duration: float, start_on_motion: bool,
           motion_deg: float, idle_stop: float = 3.0) -> int:
    from piper_sdk import C_PiperInterface_V2

    p = C_PiperInterface_V2(can_name=can)
    p.ConnectPort(piper_init=False)          # 只读，不发送任何帧
    time.sleep(1.0)
    st = p.GetArmStatus().arm_status
    print(f"[record] can={can} ctrl_mode={st.ctrl_mode} arm_status={st.arm_status}")
    if st.ctrl_mode != 0x02:
        print("[record] 警告：当前不是示教模式(0x02)，请先切到拖动示教再拖")
    if st.arm_status != 0:
        print(f"[record] 警告：arm_status=0x{st.arm_status:02X}（非 NORMAL）")

    print("[record] 开始采样：现在可以拖动机械臂（Ctrl-C 结束）", flush=True)
    period = 1.0 / max(hz, 10.0)
    samples: list[dict] = []
    t0 = time.monotonic()
    started = not start_on_motion
    last_q: list[float] | None = None
    last_print = 0.0
    last_motion = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if duration > 0 and now - t0 > duration:
                break
            j = p.GetArmJointMsgs().joint_state
            g = p.GetArmGripperMsgs().gripper_state
            q = [j.joint_1 / 1000.0, j.joint_2 / 1000.0, j.joint_3 / 1000.0,
                 j.joint_4 / 1000.0, j.joint_5 / 1000.0, j.joint_6 / 1000.0]
            gm = g.grippers_angle / 1000.0
            if not started:
                if last_q is None:
                    last_q = q
                elif max(abs(a - b) for a, b in zip(q, last_q)) > motion_deg:
                    started = True
                    print("[record] 检测到运动，开始记录", flush=True)
                else:
                    last_q = q
            if started:
                samples.append({"t": round(now - t0, 4),
                                "q": [round(v, 3) for v in q],
                                "g": round(gm, 2)})
                if last_q is not None and max(abs(a - b) for a, b in zip(q, last_q)) > 0.3:
                    last_motion = now
                elif idle_stop > 0 and now - last_motion > idle_stop and len(samples) > 20:
                    print(f"[record] 已静止 {idle_stop:.0f}s，自动结束", flush=True)
                    break
                last_q = q
            if now - last_print >= 1.0:
                last_print = now
                print(("[record] 等待运动（请拖动机械臂）" if not started
                       else f"[record] {len(samples)} 帧") + " | 关节 " +
                      " ".join(f"{v:6.1f}" for v in q) + f" | 手柄/夹爪 {gm:5.1f}mm",
                      flush=True)
            time.sleep(period)
    except KeyboardInterrupt:
        print("\n[record] 手动结束采样")
    finally:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        payload = {
            "meta": {"can": can, "hz": hz,
                     "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                     "samples": len(samples)},
            "samples": samples,
        }
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        print(f"[record] 已保存 {len(samples)} 帧 -> {out}")
    return 0


# --------------------------------------------------------------------------- #
# 回放
# --------------------------------------------------------------------------- #
def _clamp_to_limits(samples: list[dict]) -> tuple[list[dict], int]:
    """把样本关节角夹进配置的软限位内（两臂零位微小差异常见，夹紧最安全）。"""
    with open(DEFAULT_CFG, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    lims = ((cfg.get("limits") or {}).get("joint_limits_deg") or [])
    if len(lims) != 6:
        return samples, 0
    n_clamped = 0
    for smp in samples:
        q = list(smp["q"])
        for k in range(6):
            lo, hi = float(lims[k][0]), float(lims[k][1])
            v = q[k]
            if v < lo:
                q[k] = lo; n_clamped += 1
            elif v > hi:
                q[k] = hi; n_clamped += 1
        smp["q"] = q
    return samples, n_clamped


def replay(path: str, can: str, speed_scale: float, execute: bool,
           i_understand: bool, speed_percent: int, clamp_limits: bool = True) -> int:
    from robot import PiperCommander

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    samples = data.get("samples") or []
    if len(samples) < 5:
        print(f"[replay] 样本太少（{len(samples)}），先录制一段", file=sys.stderr)
        return 2
    if clamp_limits:
        samples, n_clamped = _clamp_to_limits(samples)
        if n_clamped:
            print(f"[replay] 有 {n_clamped} 个关节值超出左臂软限位，已夹紧到限位内"
                  f"（通常是两臂零位微小差异，属正常）")

    dry = not execute
    if execute and not i_understand:
        print("[replay] 拒绝执行：真机回放需 --execute --i-understand", file=sys.stderr)
        return 2
    print(f"[replay] {path}: {len(samples)} 帧, 源时长 "
          f"{samples[-1]['t'] - samples[0]['t']:.1f}s, 倍速 {speed_scale}")

    with PiperCommander(config=DEFAULT_CFG, can=can, dry_run=dry) as arm:
        arm.connect()
        if dry:
            res = arm.move_joint_trajectory(samples, speed_scale=speed_scale,
                                            speed_percent=speed_percent)
        else:
            # 先使能 → 平滑对齐到示教起点 → 连续回放
            arm.reset_abort()
            arm.enable()
            arm.hold(seconds=0.5, speed=speed_percent)
            try:
                arm.move_joints_servo(samples[0]["q"], speed_percent=speed_percent)
            except Exception as exc:  # noqa: BLE001
                print(f"[replay] 起点对齐失败: {str(exc)[:100]}", file=sys.stderr)
                arm.standby()
                return 3
            res = arm.move_joint_trajectory(samples, speed_scale=speed_scale,
                                            speed_percent=speed_percent)
            arm.standby()
    print(f"[replay] 完成: {json.dumps(res, ensure_ascii=False)[:300]}")
    return 0


# --------------------------------------------------------------------------- #
# 只读查看（确认通道/姿态）
# --------------------------------------------------------------------------- #
def probe(can: str, seconds: float) -> int:
    from piper_sdk import C_PiperInterface_V2

    p = C_PiperInterface_V2(can_name=can)
    p.ConnectPort(piper_init=False)
    time.sleep(1.0)
    t0 = time.monotonic()
    print(f"[probe] can={can} 采样 {seconds:.0f}s（Ctrl-C 结束）")
    while time.monotonic() - t0 < seconds:
        s = p.GetArmStatus().arm_status
        j = p.GetArmJointMsgs().joint_state
        g = p.GetArmGripperMsgs().gripper_state
        e = p.GetArmEndPoseMsgs().end_pose
        print(f"  ctrl={s.ctrl_mode} st={s.arm_status} "
              f"j=[{j.joint_1/1000:6.1f} {j.joint_2/1000:6.1f} {j.joint_3/1000:6.1f} "
              f"{j.joint_4/1000:6.1f} {j.joint_5/1000:6.1f} {j.joint_6/1000:6.1f}] "
              f"grip={g.grippers_angle/1000:5.1f} "
              f"pose=[{e.X_axis/1000:7.1f} {e.Y_axis/1000:7.1f} {e.Z_axis/1000:7.1f}]")
        time.sleep(0.5)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="示教录制/跨臂回放（同构型双臂）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("record", help="录制动拖示教（只读采样）")
    r.add_argument("--can", default="can1")
    r.add_argument("--out", default="teach/session.json")
    r.add_argument("--hz", type=float, default=100.0)
    r.add_argument("--duration", type=float, default=0.0, help="0=手动 Ctrl-C 结束")
    r.add_argument("--start-on-motion", action="store_true", default=True)
    r.add_argument("--motion-deg", type=float, default=1.0)
    r.add_argument("--idle-stop", type=float, default=3.0,
                   help="开始后静止这么久自动结束（0=不自动结束）")

    p_replay = sub.add_parser("replay", help="在另一台臂上回放")
    p_replay.add_argument("--in", dest="path", required=True)
    p_replay.add_argument("--can", default="can0")
    p_replay.add_argument("--speed", type=float, default=0.3,
                          help="回放倍速(0.2~1.0)；录制的拖动速度峰值可达 130°/s，建议 0.25~0.4")
    p_replay.add_argument("--speed-percent", type=int, default=10)
    p_replay.add_argument("--dry-run", action="store_true")
    p_replay.add_argument("--execute", action="store_true")
    p_replay.add_argument("--i-understand", action="store_true")
    p_replay.add_argument("--no-clamp", dest="clamp", action="store_false", default=True,
                          help="不把超限关节值夹紧（默认夹紧）")

    p_probe = sub.add_parser("probe", help="只读查看某条 CAN 上的臂状态")
    p_probe.add_argument("--can", default="can1")
    p_probe.add_argument("--seconds", type=float, default=5.0)

    args = ap.parse_args()
    if args.cmd == "record":
        return record(args.can, args.out, args.hz, args.duration,
                      args.start_on_motion, args.motion_deg, args.idle_stop)
    if args.cmd == "replay":
        return replay(args.path, args.can, args.speed, args.execute,
                      args.i_understand, args.speed_percent, args.clamp)
    return probe(args.can, args.seconds)


if __name__ == "__main__":
    raise SystemExit(main())
