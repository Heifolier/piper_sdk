#!/usr/bin/env python3
"""π0.5 ↔ PiPER 闭环/开环执行入口（安全默认 dry-run）。

流程：
    读配置 → 连 policy server → （可选）采集腕部 RGB + 机械臂状态 → 构造观测 →
    推理得到 action chunk → 解码成安全步 → 打印（dry-run）或执行（--execute）

用法：
    # 只验证「观测→推理→解码」管线（不动机械臂）
    python3 scripts/pi05_runner.py
    # 合成观测自检（无相机、无机械臂、无需 server）
    python3 scripts/pi05_runner.py --selftest
    # 真机闭环（小步、慢速，安全层兜底）
    python3 scripts/pi05_runner.py --execute --i-understand --cycles 5

安全：执行一律经 robot/control.py（单步 ≤30mm/5°、速度 ≤30%、异常自动回待机）；
本脚本默认 dry-run，必须显式 `--execute --i-understand` 才会动机械臂。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_CONFIG = "configs/pi05.yaml"


class CamStream:
    """单线程独占相机：持续取帧（供观测取最新帧 + 实时录像）。

    Orbbec 设备不能被两个线程同时 read，所以把相机读放在本线程，
    主循环只拿最新帧；录像也在这里按相机自然帧率写，画面连续。
    """

    def __init__(self, cam, writer=None, overlay_fn=None) -> None:
        import threading
        self.cam = cam
        self.writer = writer
        self.overlay_fn = overlay_fn
        self._lock = threading.Lock()
        self._latest = None
        self._stop = threading.Event()
        self._th = None
        self.frames = 0

    def start(self) -> None:
        import threading
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self) -> None:
        import cv2
        while not self._stop.is_set():
            fr = self.cam.read(timeout=1.0)
            if fr is None:
                continue
            bgr = fr[0]
            with self._lock:
                self._latest = bgr.copy()
            if self.writer is not None:
                img = bgr.copy()
                text = self.overlay_fn() if self.overlay_fn else ""
                if text:
                    cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (0, 255, 0), 2, cv2.LINE_AA)
                self.writer.write(img)
                self.frames += 1

    def frame(self, timeout: float = 2.0):
        import time
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self._lock:
                if self._latest is not None:
                    return self._latest.copy()
            time.sleep(0.01)
        return None

    def stop(self) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=2.0)


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ---------------------------------------------------------------------------
# 自检：合成观测 + 动作解码（不需要硬件/服务）
# ---------------------------------------------------------------------------
def selftest() -> int:
    from pi05.actions import apply_joint_delta, apply_pose_delta, decode_chunk
    from pi05.obs import build_piper_obs

    print("[selftest] 动作解码 ...")
    class _St:
        joints_deg = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        gripper_mm = 30.0
        x_mm, y_mm, z_mm = 100.0, 0.0, 200.0
        rx_deg, ry_deg, rz_deg = -120.0, 5.0, -90.0

    cfg = {
        "action": {"delta_trans_scale_mm": 10.0, "delta_rot_scale_deg": 10.0,
                   "delta_joint_scale_deg": 5.0, "gripper_threshold": 0.5,
                   "gripper_max_mm": 69.3, "clamp_action": 5.0},
        "safety": {"max_delta_mm": 20.0, "max_delta_deg": 5.0},
    }
    droid = np.array([[0.1, -0.2, 0.3, 0.0, 0.0, 0.05, 0.9, 0.0],
                      [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0]])
    steps = decode_chunk("droid", droid, cfg)
    assert steps[0].kind == "pose"
    assert abs(steps[0].delta[0] - 1.0) < 1e-9, steps[0]
    assert steps[0].gripper_mm == 69.3, steps[0].gripper_mm  # 0.9>0.5 -> 张开
    assert steps[1].clipped, "超限动作应被截断"
    assert steps[1].delta[0] == 20.0, steps[1]  # 5.0*10=50 -> clamp 20mm
    print("  droid:", [(round(s.delta[0], 2), s.gripper_mm, s.clipped) for s in steps])

    piper = np.array([[0.2, -0.2, 0.0, 0.0, 0.0, 0.0, 0.2]])
    ps = decode_chunk("piper", piper, cfg)
    assert ps[0].kind == "joint" and ps[0].gripper_mm == 0.0
    print("  piper:", ps[0].delta[:3], "grip", ps[0].gripper_mm)

    p2 = apply_pose_delta((100, 0, 200, -120, 5, -90), (1, 2, 3, 4, 5, 6))
    assert p2 == (101.0, 2.0, 203.0, -116.0, 10.0, -84.0), p2
    j2 = apply_joint_delta([1, 2, 3, 4, 5, 6], [0.1] * 6)
    assert abs(j2[0] - 1.1) < 1e-9
    print("  pose/joint 增量 OK")

    print("[selftest] 观测构造 ...")
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    b = build_piper_obs(bgr, _St(), prompt="put the block into the box", image_size=224)
    img = b.obs["observation/wrist_image"]
    st = b.obs["observation/state"]
    assert img.shape == (224, 224, 3), img.shape
    assert st.shape == (7,), st.shape
    assert b.obs["prompt"] == "put the block into the box"
    print("  image", img.shape, "state", np.round(st, 3))
    print("[selftest] PASS ✅")
    return 0


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--schema", choices=["droid", "piper"], default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--server-host", default=None)
    ap.add_argument("--server-port", type=int, default=None)
    ap.add_argument("--cycles", type=int, default=1, help="推理-执行的闭环轮数")
    ap.add_argument("--horizon", type=int, default=None, help="每轮执行前 N 步")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--i-understand", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-robot", action="store_true", help="不连机械臂（只测观测+推理）")
    ap.add_argument("--out", default="debug/pi05")
    ap.add_argument("--record", default=None,
                    help="录像输出 mp4 路径（仅在 --execute 时生效）")
    ap.add_argument("--record-fps", type=float, default=10.0, help="录像帧率")
    ap.add_argument("--mode", choices=["steps", "servo"], default="servo",
                    help="steps=逐步执行（旧行为）；servo=每轮把动作块合成一个位置伺服目标")
    ap.add_argument("--max-delta-mm", type=float, default=None,
                    help="覆盖单步平移限幅（默认取 config）")
    ap.add_argument("--max-delta-deg", type=float, default=None,
                    help="覆盖单步旋转限幅（默认取 config）")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    cfg = load_cfg(args.config)
    schema = args.schema or cfg.get("schema", "droid")
    srv = cfg.get("server", {})
    host = args.server_host or srv.get("host", "127.0.0.1")
    port = args.server_port or int(srv.get("port", 8000))
    prompt = args.prompt or cfg.get("observation", {}).get("prompt", "do something")
    horizon = args.horizon or int(cfg.get("action", {}).get("open_loop_horizon", 8))
    exec_hz = float(cfg.get("action", {}).get("exec_hz", 10.0))
    speed = int(cfg.get("safety", {}).get("speed_percent", 8))
    max_delta_mm = float(args.max_delta_mm if args.max_delta_mm is not None
                         else cfg.get("safety", {}).get("max_delta_mm", 20.0))
    max_delta_deg = float(args.max_delta_deg if args.max_delta_deg is not None
                          else cfg.get("safety", {}).get("max_delta_deg", 5.0))

    if args.execute and not args.i_understand:
        print("[pi05] 拒绝执行：真机运动需 --execute --i-understand", file=sys.stderr)
        return 2

    dry = not args.execute
    os.makedirs(args.out, exist_ok=True)

    from pi05.actions import decode_chunk
    from pi05.client import PolicyClient
    from pi05.obs import build_obs

    cam = None
    arm = None
    commander = None
    print(f"[pi05] server={host}:{port} schema={schema} dry_run={dry} "
          f"cycles={args.cycles} horizon={horizon}", flush=True)
    try:
        with PolicyClient(
            host=host, port=port,
            ping_interval=srv.get("ping_interval"),
            close_timeout=float(srv.get("close_timeout_s", 180)),
            connect_retries=int(srv.get("connect_retries", 3)),
        ) as client:
            print(f"[pi05] 已连接，server metadata={client.metadata}", flush=True)

            from drivers.depth_camera import DepthCamera
            from drivers.piper_robot import PiperRobot

            cam = DepthCamera(640, 480, 30)
            intr = cam.start()
            print(f"[pi05] 相机就绪 {intr.width}x{intr.height}", flush=True)
            arm = PiperRobot(can="can0", poll_hz=200)
            arm.start()

            if not dry:
                from robot import PiperCommander

                commander = PiperCommander(
                    config="configs/robot_control.yaml", can="can0", dry_run=False)
                commander.connect()
                commander.enable()
                commander.hold(seconds=0.5, speed=speed)

            overlay_state = {"text": ""}
            writer = None
            if args.record and not dry:
                os.makedirs(os.path.dirname(args.record) or ".", exist_ok=True)
                writer = cv2.VideoWriter(
                    args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                    float(args.record_fps), (640, 480))
                print(f"[pi05] 录像 -> {args.record} ({args.record_fps}fps)", flush=True)
            cam_stream = CamStream(cam, writer=writer,
                                   overlay_fn=lambda: overlay_state["text"])
            cam_stream.start()

            for cyc in range(args.cycles):
                if arm is not None and cfg.get("safety", {}).get("require_steady_before_infer", True):
                    t0 = time.monotonic()
                    while not arm.is_steady(window_s=float(
                            cfg.get("safety", {}).get("steady_window_s", 0.3))):
                        if time.monotonic() - t0 > 5.0:
                            print("[pi05] 警告：等待静止超时，继续推理")
                            break
                        time.sleep(0.05)
                bgr = cam_stream.frame(timeout=2.0)
                if bgr is None:
                    print("[pi05] 读帧超时，跳过本轮")
                    continue
                st = arm.state()
                if st is None:
                    print("[pi05] 无机械臂状态，跳过本轮")
                    continue
                obs_kwargs = {"image_size": int(cfg.get("observation", {}).get("image_size", 224))}
                if schema == "piper":
                    obs_kwargs["joint_unit"] = str(
                        cfg.get("observation", {}).get("joint_unit", "rad"))
                bundle = build_obs(schema, bgr, st, prompt, **obs_kwargs)
                t_inf = time.monotonic()
                resp = client.infer(bundle.obs)
                inf_ms = (time.monotonic() - t_inf) * 1000.0
                acts = np.asarray(resp["actions"])
                steps = decode_chunk(schema, acts, cfg)
                n_clip = sum(1 for s in steps if s.clipped)
                print(f"[pi05] cycle {cyc}: infer {inf_ms:.1f} ms, actions {acts.shape}, "
                      f"decoded {len(steps)} steps, clipped {n_clip}", flush=True)
                print("        pose=", np.round(bundle.pose_mm_deg, 1),
                      "gripper=", round(bundle.gripper_mm, 1), flush=True)
                for i, s in enumerate(steps[:min(3, len(steps))]):
                    print(f"        step{i}: {s.kind} delta={np.round(s.delta, 2)} "
                          f"grip={s.gripper_mm} clipped={s.clipped}", flush=True)
                with open(os.path.join(args.out, f"cycle{cyc}_actions.json"), "w") as fh:
                    json.dump({"schema": schema, "infer_ms": inf_ms,
                               "actions": acts.tolist(),
                               "decoded": [{"kind": s.kind, "delta": s.delta,
                                            "gripper_mm": s.gripper_mm,
                                            "clipped": s.clipped} for s in steps],
                               "obs_pose": bundle.pose_mm_deg,
                               "obs_gripper_mm": bundle.gripper_mm}, fh, ensure_ascii=False)

                if dry:
                    print("[pi05] dry-run：不执行动作", flush=True)
                    continue

                # ---- 执行 ----
                assert commander is not None
                if args.mode == "servo":
                    # 位置伺服：把本批动作块的位移/转角累加成一个绝对目标，
                    # 由固件自己规划加减速（不逐 10ms 改目标，避免速度脉动）。
                    acc = np.zeros(6)
                    for s_ in steps[:horizon]:
                        d = np.asarray(s_.delta, dtype=float)
                        if s_.kind == "pose":
                            acc += d[:6]
                    st_now = commander.read_state()
                    g_last = None
                    for s_ in steps[:horizon]:
                        if s_.gripper_mm is not None:
                            g_last = s_.gripper_mm
                    if st_now is not None:
                        from robot.smooth import servo_config
                        scfg = servo_config(commander)
                        lim_mm = float(scfg["max_step_mm"])
                        lim_deg = float(scfg["max_step_deg"])
                        for k in range(3):
                            acc[k] = float(np.clip(acc[k], -lim_mm, lim_mm))
                        for k in range(3, 6):
                            acc[k] = float(np.clip(acc[k], -lim_deg, lim_deg))
                        base = (st_now.x_mm, st_now.y_mm, st_now.z_mm,
                                st_now.rx_deg, st_now.ry_deg, st_now.rz_deg)
                        tgt = tuple(base[i] + acc[i] for i in range(6))
                        # 按**测地角/直线距离**再缩一次：逐轴限幅不足以保证合成姿态不超限
                        from robot.ik import pose_delta as _pd
                        dp, dr = _pd(base, tgt)
                        if dr > lim_deg * 0.9 and dr > 1e-6:
                            k = (lim_deg * 0.9) / dr
                            acc[3:] *= k
                            tgt = tuple(base[i] + acc[i] for i in range(6))
                            dp, dr = _pd(base, tgt)
                        if dp > lim_mm * 0.95 and dp > 1e-6:
                            k = (lim_mm * 0.95) / dp
                            acc[:3] *= k
                            tgt = tuple(base[i] + acc[i] for i in range(6))
                        overlay_state["text"] = (
                            f"pi05 servo cyc {cyc} d=({acc[0]:+.0f},{acc[1]:+.0f},{acc[2]:+.0f})mm")
                        try:
                            res = commander.move_pose_servo(*tgt, speed_percent=speed)
                            print(f"[pi05] cycle {cyc} servo 目标 "
                                  f"({tgt[0]:.1f},{tgt[1]:.1f},{tgt[2]:.1f}) "
                                  f"到位误差 {res.get('delta_mm')}mm", flush=True)
                        except Exception as exc:  # noqa: BLE001
                            if "0x04" in str(exc):
                                try:
                                    from robot import recover_joint_limits
                                    recover_joint_limits(commander, speed=speed)
                                except Exception:  # noqa: BLE001
                                    pass
                                print("[pi05] 0x04 已恢复，跳过本循环", flush=True)
                            else:
                                raise
                        if g_last is not None:
                            try:
                                commander.gripper(g_last, effort=int(
                                    cfg.get("safety", {}).get("gripper_effort", 700)))
                            except Exception:  # noqa: BLE001
                                pass
                    print(f"[pi05] cycle {cyc} 执行完成（servo）", flush=True)
                    continue
                skip_cycle = False
                for i, s in enumerate(steps[:horizon]):
                    if skip_cycle:
                        break
                    overlay_state["text"] = (
                        f"pi05 cyc {cyc} step {i} d=({s.delta[0]:+.0f},{s.delta[1]:+.0f},{s.delta[2]:+.0f})mm")
                    st_now = commander.read_state()
                    if st_now is None:
                        break
                    if int(getattr(st_now, "arm_status", 0)) == 0x04:
                        try:
                            from robot import recover_joint_limits
                            recover_joint_limits(commander, speed=speed)
                            print("[pi05] 检测到 0x04，已恢复关节限位，跳过本循环", flush=True)
                        except Exception as exc:  # noqa: BLE001
                            print("[pi05] 0x04 恢复失败:", str(exc)[:80], flush=True)
                        skip_cycle = True
                        break
                    try:
                        if s.kind == "pose":
                            tgt = (st_now.x_mm + float(np.clip(s.delta[0], -max_delta_mm, max_delta_mm)),
                                   st_now.y_mm + float(np.clip(s.delta[1], -max_delta_mm, max_delta_mm)),
                                   st_now.z_mm + float(np.clip(s.delta[2], -max_delta_mm, max_delta_mm)),
                                   st_now.rx_deg + float(np.clip(s.delta[3], -max_delta_deg, max_delta_deg)),
                                   st_now.ry_deg + float(np.clip(s.delta[4], -max_delta_deg, max_delta_deg)),
                                   st_now.rz_deg + float(np.clip(s.delta[5], -max_delta_deg, max_delta_deg)))
                            commander.move_pose(*tgt, speed_percent=speed)
                        else:
                            tgt_j = [j + float(np.clip(d, -max_delta_deg, max_delta_deg))
                                     for j, d in zip(st_now.joints_deg, s.delta)]
                            commander.move_joints(tgt_j, speed=speed)
                    except Exception as exc:  # noqa: BLE001
                        if "0x04" in str(exc):
                            # 固件目标超关节限位：把目标夹回限位内后继续下一轮推理
                            try:
                                from robot import recover_joint_limits
                                recover_joint_limits(commander, speed=speed)
                                print("[pi05] 0x04 已恢复，跳过本循环余下步骤", flush=True)
                            except Exception as exc2:  # noqa: BLE001
                                print("[pi05] 0x04 恢复失败:", str(exc2)[:80], flush=True)
                            skip_cycle = True
                            break
                        raise
                    if s.gripper_mm is not None:
                        try:
                            commander.gripper(s.gripper_mm, effort=int(
                                cfg.get("safety", {}).get("gripper_effort", 700)))
                        except Exception:  # noqa: BLE001 夹爪堵转不致命
                            pass
                    time.sleep(max(0.0, 1.0 / exec_hz - 0.05))
                print(f"[pi05] cycle {cyc} 执行完成", flush=True)
    finally:
        try:
            if 'cam_stream' in dir() and cam_stream is not None:
                cam_stream.stop()
        except Exception:  # noqa: BLE001
            pass
        if 'writer' in dir() and writer is not None:
            try:
                writer.release()
                print("[pi05] 录像已保存", flush=True)
            except Exception:  # noqa: BLE001
                pass
        if commander is not None:
            try:
                commander.standby()
            except Exception:  # noqa: BLE001
                pass
        if arm is not None:
            arm.stop()
        if cam is not None:
            cam.stop()
    print("[pi05] 结束", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
