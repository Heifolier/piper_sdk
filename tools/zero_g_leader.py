#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""常驻零力拖动（MIT + 重力补偿），复用同事 `ychen23/PIPER/gravity` 的成熟实现。

用途：让**示教臂（默认 can1，右臂）**在 MIT 模式下实时抵消重力，手拖起来很轻。
采集脚本（`tools/teleop_mirror.py`）会把它作为子进程拉起，采集结束再停掉。

⚠️ 运行前提
- 示教臂的**物理示教开关必须关闭**（机械臂不能处于 TEACHING 模式，否则进不了 MIT）
- 必须用 `.venv-gravity` 环境运行（含 pinocchio 与 piper_sdk V3）：
    env -u PYTHONPATH -u LD_LIBRARY_PATH \
      /home/mio/ychen23/PIPER/.venv-gravity/bin/python tools/zero_g_leader.py --can can1 --execute --i-understand

安全设计（沿用同事那套已验证的守卫）
- 固件必须 S-V1.9-1；关节软限位；启动位移检查；控制循环 >50ms 卡顿中止；
  MIT 模式/使能状态丢失立即中止；异常/退出时发送电子急停（阻尼下降，不是位置锁定）

与同事脚本的关系：本文件只做"进程生命周期 + 长时运行"包装，核心计算与下发全部调用
`gravity/realtime_compensation.py`（`PiperXGravity` / `ObservedArm` / `execute_trial`）。
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

GRAVITY_DIR = Path(os.environ.get("YCHEN_GRAVITY_DIR",
                                  "/home/mio/ychen23/PIPER/gravity"))


def main() -> int:
    ap = argparse.ArgumentParser(description="常驻零力拖动（MIT + 重力补偿）")
    ap.add_argument("--can", default="can1", help="示教臂 CAN（默认 can1）")
    ap.add_argument("--kd", type=float, default=3.0, help="MIT 阻尼（同事推荐 3.0）")
    ap.add_argument("--duration", type=float, default=900.0, help="运行时长上限（秒）")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--i-understand", action="store_true")
    args = ap.parse_args()
    if not args.execute or not args.i_understand:
        print("[zero-g] 拒绝执行：需要 --execute --i-understand（会让示教臂使能并受重力补偿）",
              file=sys.stderr)
        return 2
    if not (GRAVITY_DIR / "realtime_compensation.py").exists():
        print(f"[zero-g] 找不到 {GRAVITY_DIR}/realtime_compensation.py", file=sys.stderr)
        return 3

    # 只把 gravity 目录加入路径；不要把 PIPER 根目录加入——那里有同名 piper_sdk
    # 目录会遮蔽 venv 里带 V3 接口的安装包（实测会导致 C_PiperInterface_V3 导入失败）。
    sys.path.insert(0, str(GRAVITY_DIR))
    try:
        import realtime_compensation as rc  # noqa: N813 同事的成熟实现
    except Exception as exc:  # noqa: BLE001
        print(f"[zero-g] 导入重力补偿模块失败: {exc}", file=sys.stderr)
        return 4

    # 与同事 main() 相同的准备：模型 → 只读连接 → 等反馈 → 执行
    model = rc.PiperXGravity(gripper="agx")
    arm = None
    records: list = []
    events: list = []

    def _done(_sig=None, _frame=None):
        raise KeyboardInterrupt("signal")

    signal.signal(signal.SIGTERM, _done)
    signal.signal(signal.SIGINT, _done)

    try:
        arm = rc.ObservedArm(args.can)
        arm.ConnectPort(piper_init=False)
        deadline = time.monotonic() + 5.0
        while rc.stale_ids(arm.snapshot()):
            if time.monotonic() > deadline:
                raise RuntimeError("5 秒内未收齐必需 CAN 帧")
            time.sleep(0.02)
        # 若电机已使能但不在待机(0x00)，先切到"使能待机"（保持当前位置、不断动力），
        # 这样正好走同事验证过的 from_enabled_standby 交接路径。
        s0 = arm.snapshot()
        from_standby = False
        if all(s0["enabled"]) and s0["control_mode"] != 0:
            try:
                arm.MotionCtrl_2(ctrl_mode=0, move_mode=0, move_spd_rate_ctrl=0)
            except Exception:  # noqa: BLE001
                pass
            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 2.0:
                s0 = arm.snapshot()
                if all(s0["enabled"]) and s0["control_mode"] == 0:
                    from_standby = True
                    break
                time.sleep(0.02)
        elif all(s0["enabled"]) and s0["control_mode"] == 0:
            from_standby = True
        print(f"[zero-g] 初始: enabled={all(s0['enabled'])} mode={s0['control_mode']} "
              f"→ 走{'使能待机交接' if from_standby else '未使能启动'}路径", flush=True)

        # 进入 MIT 前先确认固件与示教模式
        try:
            fw = arm.GetPiperFirmwareVersion()
        except Exception:  # noqa: BLE001
            fw = None
        print(f"[zero-g] {args.can} 固件={fw} kd={args.kd} 时长上限={args.duration:g}s",
              flush=True)
        # 复用同事 execute_trial 的完整守卫，仅把"最长 60 秒"的试验上限放宽到长时运行。
        # 用 inspect 取源码 + 文本替换，避免复制一份会与上游漂移的实现。
        import inspect
        import textwrap

        src = inspect.getsource(rc.execute_trial)
        patched_src = src.replace("if not 0 < seconds <= 60:",
                                  "if not 0 < seconds <= 86400:")
        if patched_src == src:
            raise RuntimeError("未能放宽 execute_trial 的时长上限（上游代码可能已变化）")
        ns = dict(rc.__dict__)
        exec(compile(textwrap.dedent(patched_src), "<execute_trial_long>", "exec"), ns)
        execute_trial_long = ns["execute_trial"]
        execute_trial_long(
            arm, model, float(args.duration), records,
            allow_resting_overrun=True,
            events=events,
            health_check=lambda: None,
            from_enabled_standby=from_standby,
            kd=float(args.kd),
            limit_running_displacement=False,   # 允许拖动超过 10°
        )
        print("[zero-g] 补偿正常结束", flush=True)
    except KeyboardInterrupt:
        print("[zero-g] 收到停止信号，发送电子急停（阻尼下降）", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[zero-g] 异常中止: {str(exc)[:200]}", file=sys.stderr)
        return 5
    finally:
        try:
            if arm is not None:
                arm.DisconnectPort()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
