#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键实时示教采集（leader-follower）：回零 → 对齐 → 实时跟随 → 分集保存。

典型使用（在机器人主机终端里跑）::

    python3 tools/teleop_mirror.py --oneclick

流程：
1. 检查两臂；左臂(follower)回零点（基准位），夹爪全开；
2. 提示你把右臂(leader)拖到起点，按回车开始（也可直接开始，左臂会对齐到右臂当前姿态）；
3. 左臂实时跟随右臂（100Hz，关节限速 150°/s，限位自动夹紧）；
4. 数据按集保存：``data/teleop/<时间>/episode_0001.jsonl`` ...
   - **回车**：结束当前集，开始下一集
   - **q + 回车**（或 Ctrl-C）：结束采集，两臂回待机，写 meta.json
5. 结束时打印每集帧数/时长与目录。

非交互/脚本调用可用 ``--duration``、``--episodes``/``--no-episodes`` 等参数。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import sys
import threading
import time
from datetime import datetime

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_CFG = "configs/robot_control.yaml"
HOME_POSE = (95.8, -0.4, 183.4, -118.6, 6.3, -92.2)


# --------------------------------------------------------------------------- #
class CameraRecorder:
    """腕部相机录像线程（可选；相机独占）。"""

    def __init__(self, path: str) -> None:
        self.path = path
        self.thread = None
        self.stop_ev = threading.Event()
        self.frames = 0
        self.error: Exception | None = None

    def _loop(self) -> None:
        import cv2

        from drivers.depth_camera import DepthCamera

        try:
            cam = DepthCamera(640, 480, 30)
            cam.start()
            writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     12.5, (640, 480))
            try:
                while not self.stop_ev.is_set():
                    fr = cam.read(timeout=1.0)
                    if fr is None:
                        continue
                    writer.write(fr[0])
                    self.frames += 1
            finally:
                writer.release()
                cam.stop()
        except Exception as exc:  # noqa: BLE001
            self.error = exc

    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_ev.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)


# --------------------------------------------------------------------------- #
def _home_left(arm, speed: int) -> None:
    from robot.ik import numeric_ik

    cur = list(arm.read_state().joints_deg)
    best = None
    for seed in (cur, [0, 50, -50, 30, 0, 0], [0, 30, -30, 20, 60, 0]):
        ik = numeric_ik(HOME_POSE, seed, max_iter=300, tol_mm=0.5, tol_deg=1.5)
        if best is None or (ik["pos_err_mm"] + ik["rot_err_deg"]
                            < best["pos_err_mm"] + best["rot_err_deg"]):
            best = ik
        if ik["converged"]:
            best = ik
            break
    arm.move_joints_servo(list(best["joints_deg"]), speed_percent=min(speed, 15))
    print("[oneclick] 左臂已回零点（基准位）", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="实时示教采集（拖动 leader，follower 跟随并分集录数据）")
    ap.add_argument("--oneclick", action="store_true",
                    help="一键模式：左臂回零 + 等待回车开始 + 分集采集")
    ap.add_argument("--leader", default="can1")
    ap.add_argument("--follower", default="can0")
    ap.add_argument("--speed", type=int, default=30, help="follower 速度百分比(1~30)")
    ap.add_argument("--speed-scale", type=float, default=1.0)
    ap.add_argument("--command-hz", type=float, default=100.0)
    ap.add_argument("--out-root", default="data/teleop")
    ap.add_argument("--home-left", action="store_true", default=False)
    ap.add_argument("--episodes", dest="episodes", action="store_true", default=True)
    ap.add_argument("--no-episodes", dest="episodes", action="store_false")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--duration", type=float, default=0.0, help="0=手动结束")
    ap.add_argument("--zero-g-leader", dest="zero_g", action="store_true", default=False,
                    help="实验特性：给示教臂(can1)做 MIT 重力补偿（默认关闭；"
                         "需关闭该臂示教开关且全程承托，失效时臂会阻尼下降）")
    ap.add_argument("--no-zero-g", dest="zero_g", action="store_false",
                    help="不对示教臂做重力补偿（默认，保持示教模式拖动）")
    args = ap.parse_args()
    if args.oneclick:
        args.home_left = True

    from piper_sdk import C_PiperInterface_V2

    from robot import PiperCommander

    # SIGTERM 也走优雅退出（后台 nohup 启动时 SIGINT 可能被忽略），
    # 保证 meta.json / report.json 正常落盘。
    def _term(_sig, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)

    # 检测同事的 3D 控制台是否在运行（它读 can0/can1；只观察/急停可以，别点使能）
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _sk:
            _sk.settimeout(0.3)
            if _sk.connect_ex(("127.0.0.1", 8765)) == 0:
                print("[oneclick] 注意：同事的 3D 控制台正在运行（8765）。"
                      "请只用于观察/急停，不要在该页面点【使能/开始】，否则会抢占 can0。",
                      flush=True)
    except Exception:  # noqa: BLE001
        pass

    with open(DEFAULT_CFG, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    tp = (cfg.get("teleop") or (cfg.get("motion") or {}).get("teleop") or {})
    max_vel = float(tp.get("max_joint_vel_deg_s", 150.0))
    handle_max = float(tp.get("handle_max_mm", 102.0))
    grip_max = float(tp.get("gripper_max_mm", 100.0))
    grip_slew = float(tp.get("gripper_slew_mm_s", 250.0))
    grip_send_hz = float(tp.get("gripper_send_hz", 20.0))
    limits = ((cfg.get("limits") or {}).get("joint_limits_deg") or [])

    arm = None
    if not args.dry_run:
        arm = PiperCommander(config=DEFAULT_CFG, can=args.follower)
        try:
            arm.connect(); arm.reset_abort(); arm.enable()
            try:
                from robot import recover_joint_limits
                recover_joint_limits(arm, speed=5)
            except Exception:  # noqa: BLE001
                pass
            arm.hold(seconds=0.4, speed=args.speed)
            if args.home_left:
                _home_left(arm, args.speed)
            arm.set_mode(0x01, args.speed)
        except BaseException:
            try:
                arm.standby()
            except Exception:  # noqa: BLE001
                pass
            raise

    leader = C_PiperInterface_V2(can_name=args.leader)
    leader.ConnectPort(piper_init=False)
    time.sleep(1.0)
    ls = leader.GetArmStatus().arm_status
    print(f"[oneclick] leader {args.leader}: ctrl_mode={ls.ctrl_mode} status={ls.arm_status}")
    if ls.ctrl_mode != 0x02:
        print("[oneclick] 警告：leader 不在拖动示教模式(0x02)，请先把示教开关打开")

    # ---- 零力拖动：给示教臂(can1)拉起 MIT 重力补偿子进程 ----
    zg_proc = None
    zg_log = None
    if not args.dry_run and args.zero_g and arm is not None:
        if ls.ctrl_mode == 0x02:
            print("[oneclick] 示教臂仍处于 TEACHING 模式 → 跳过零力拖动（需关闭该臂示教开关）",
                  flush=True)
        else:
            import subprocess
            zg_py = "/home/mio/ychen23/PIPER/.venv-gravity/bin/python"
            zg_env = {k: v for k, v in os.environ.items()
                      if k not in ("PYTHONPATH", "LD_LIBRARY_PATH")}
            zg_cmd = [zg_py, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "zero_g_leader.py"),
                      "--can", args.leader, "--execute", "--i-understand",
                      "--duration", str(max(60.0, (args.duration or 900.0) + 30.0))]
            print(f"[oneclick] 启动示教臂零力拖动: {args.leader}", flush=True)
            zg_log = open(os.path.join(args.out_root or ".", "zero_g_leader.log"), "a")
            zg_proc = subprocess.Popen(zg_cmd, env=zg_env, stdout=subprocess.PIPE,
                                       stderr=zg_log, text=True, bufsize=1)
            ready = False
            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 20.0:
                line = zg_proc.stdout.readline() if zg_proc.stdout else ""
                if not line:
                    if zg_proc.poll() is not None:
                        break
                    time.sleep(0.1)
                    continue
                print("[zero-g] " + line.strip(), flush=True)
                if ("COMPENSATION START" in line) or ("固件=" in line):
                    ready = True
                if ready and ("COMPENSATION START" in line):
                    break
            if not ready:
                print("[oneclick] 零力拖动启动失败（右臂示教开关是否已关闭？），继续用示教模式拖动",
                      flush=True)
                try:
                    zg_proc.terminate()
                except Exception:  # noqa: BLE001
                    pass
                zg_proc = None

    def read_leader():
        j = leader.GetArmJointMsgs().joint_state
        g = leader.GetArmGripperMsgs().gripper_state
        q = [j.joint_1 / 1000.0, j.joint_2 / 1000.0, j.joint_3 / 1000.0,
             j.joint_4 / 1000.0, j.joint_5 / 1000.0, j.joint_6 / 1000.0]
        return q, g.grippers_angle / 1000.0

    lq, lg = read_leader()
    print("[oneclick] leader 关节: " + " ".join(f"{v:6.1f}" for v in lq))
    if arm is not None:
        tgt0 = [max(min(v, hi), lo) for v, (lo, hi) in
                ((v, limits[k] if k < len(limits) else (-180, 180))
                 for k, v in enumerate(lq))]
        try:
            arm.move_joints_servo(tgt0, speed_percent=min(args.speed, 15))
            print("[oneclick] 左臂已对齐到 leader 起点")
        except Exception as exc:  # noqa: BLE001
            print(f"[oneclick] 起点对齐警告: {str(exc)[:100]}")

    if args.oneclick and sys.stdin.isatty():
        input("[oneclick] 把右臂拖到起点后按【回车】开始采集（Ctrl-C 取消）…")

    # ---- 会话/分集 ----
    sess_dir = None
    meta_path = None
    rec_meta: dict = {}
    if not args.no_record:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        sess_dir = os.path.join(args.out_root, f"teleop_{ts}")
        os.makedirs(sess_dir, exist_ok=True)
        meta_path = os.path.join(sess_dir, "meta.json")
        rec_meta = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "leader_can": args.leader, "follower_can": args.follower,
                    "speed_percent": args.speed, "speed_scale": args.speed_scale,
                    "max_joint_vel_deg_s": max_vel,
                    "handle_max_mm": handle_max, "gripper_max_mm": grip_max,
                    "episodes": []}
        # 参数快照（含配置文件哈希，便于复现）
        try:
            with open(DEFAULT_CFG, "rb") as _cf:
                _raw = _cf.read()
            params = {
                "git_commit": os.popen("git -C . rev-parse --short HEAD 2>/dev/null")
                                .read().strip(),
                "config_file": DEFAULT_CFG,
                "config_sha256": hashlib.sha256(_raw).hexdigest()[:16],
                "config": cfg,
                "python": sys.version.split()[0],
                "host": socket.gethostname(),
                "args": vars(args),
            }
            with open(os.path.join(sess_dir, "params.json"), "w", encoding="utf-8") as _pf:
                json.dump(params, _pf, ensure_ascii=False, indent=2)
        except Exception as _exc:  # noqa: BLE001
            print(f"[oneclick] 参数快照写入失败（不影响采集）: {str(_exc)[:80]}")
        # 目录内说明（脱离仓库也能看懂）
        with open(os.path.join(sess_dir, "README.md"), "w", encoding="utf-8") as _rf:
            _rf.write(
                "# 示教采集会话\n\n"
                f"- 时间：{rec_meta['started_at']}\n"
                f"- leader（示教臂）：{args.leader}；follower（执行臂）：{args.follower}\n"
                f"- 采样：100Hz；跟随速度：{args.speed}%\n\n"
                "## 文件\n\n"
                "| 文件 | 说明 |\n|---|---|\n"
                "| `episode_000N.jsonl` | 第 N 集，每行一个 100Hz 样本 |\n"
                "| `meta.json` | 会话信息 + 每集帧数/时长 |\n"
                "| `params.json` | 控制参数快照 + 配置文件哈希 + git commit |\n"
                "| `report.json` | 每集统计（跟随误差、关节范围、夹爪范围） |\n"
                "| `wrist.mp4` | 腕部相机录像（若开启 `--camera`） |\n\n"
                "## 样本字段\n\n"
                "| 字段 | 含义 |\n|---|---|\n"
                "| `t` | 会话内时间（s） |\n"
                "| `leader_q` | 示教臂关节角 6 维（deg） |\n"
                "| `leader_g` | 示教手柄握合量（mm，0~102） |\n"
                "| `cmd_q` | 下发执行臂的目标关节角（deg） |\n"
                "| `follower_q` | 执行臂实际关节角（deg，主数据） |\n"
                "| `follower_g` | 执行臂夹爪实际开口（mm） |\n"
                "| `gripper_cmd` | 夹爪目标开口（mm） |\n")
        print(f"[oneclick] 数据目录: {sess_dir}（含 params.json / report.json / README.md）")

    cam = None
    if args.camera and sess_dir:
        cam = CameraRecorder(os.path.join(sess_dir, "wrist.mp4"))
        cam.start()

    ctrl = {"split": False, "quit": False}
    if args.episodes:
        def _stdin_loop() -> None:
            for line in sys.stdin:
                s_ = line.strip().lower()
                if s_ in {"q", "quit", "exit"}:
                    ctrl["quit"] = True
                    break
                ctrl["split"] = True

        threading.Thread(target=_stdin_loop, daemon=True).start()
        print("[oneclick] 操作：**回车**=结束当前集并开始下一集；**q 回车**=结束采集\n", flush=True)

    ep_index, ep_n, ep_start = 1, 0, time.monotonic()
    # 每集统计累加器（跟随误差 / 关节范围 / 夹爪范围）
    import numpy as _np
    st = {"err_sum": _np.zeros(6), "err_max": _np.zeros(6), "err_n": 0,
          "lead_min": _np.full(6, 1e9), "lead_max": _np.full(6, -1e9),
          "foll_min": _np.full(6, 1e9), "foll_max": _np.full(6, -1e9),
          "grip_min": 1e9, "grip_max": -1e9}
    ep_fh = ep_path = None

    def open_ep(i: int):
        if sess_dir is None or not args.episodes:
            return None, None
        p_ = os.path.join(sess_dir, f"episode_{i:04d}.jsonl")
        return open(p_, "w", encoding="utf-8"), p_

    def close_ep(fh_, p_, i_, start_, n_):
        if fh_ is None:
            return
        fh_.close()
        entry = {"episode": i_, "file": os.path.basename(p_),
                 "samples": n_, "duration_s": round(time.monotonic() - start_, 2)}
        if st["err_n"] > 0:
            entry["follow_err_deg"] = {
                "mean": [round(float(v), 2) for v in st["err_sum"] / st["err_n"]],
                "max": [round(float(v), 2) for v in st["err_max"]],
            }
        for key, dst in (("lead_min", "leader_min_deg"), ("lead_max", "leader_max_deg"),
                         ("foll_min", "follower_min_deg"), ("foll_max", "follower_max_deg")):
            arr = st[key]
            if arr[0] < 1e8:
                entry[dst] = [round(float(v), 1) for v in arr]
        if st["grip_min"] < 1e8:
            entry["gripper_mm"] = {"min": round(st["grip_min"], 1),
                                   "max": round(st["grip_max"], 1)}
        rec_meta["episodes"].append(entry)
        # 重置
        st.update({"err_sum": _np.zeros(6), "err_max": _np.zeros(6), "err_n": 0,
                   "lead_min": _np.full(6, 1e9), "lead_max": _np.full(6, -1e9),
                   "foll_min": _np.full(6, 1e9), "foll_max": _np.full(6, -1e9),
                   "grip_min": 1e9, "grip_max": -1e9})
        print(f"[oneclick] 第 {i_} 集完成：{n_} 帧 "
              f"{round(time.monotonic() - start_, 1)}s -> {os.path.basename(p_)}", flush=True)

    if args.episodes:
        ep_fh, ep_path = open_ep(ep_index)

    print("\n[oneclick] 开始实时跟随：现在拖动右臂\n", flush=True)
    period = 1.0 / max(args.command_hz, 30.0)
    last_cmd = None
    last_hb = last_grip = -1e9
    grip_state = None
    n, t0 = 0, time.monotonic()
    summary: dict = {}
    try:
        nxt = time.perf_counter()
        while True:
            now = time.monotonic()
            if args.duration > 0 and now - t0 > args.duration:
                break
            if ctrl["quit"]:
                break
            if args.episodes and ctrl["split"]:
                ctrl["split"] = False
                close_ep(ep_fh, ep_path, ep_index, ep_start, ep_n)
                ep_index += 1
                ep_n, ep_start = 0, time.monotonic()
                ep_fh, ep_path = open_ep(ep_index)

            lq, lg = read_leader()
            target = []
            for k in range(6):
                v = lq[k] * args.speed_scale
                if k < len(limits):
                    lo, hi = float(limits[k][0]), float(limits[k][1])
                    v = max(lo, min(hi, v))
                if last_cmd is not None:
                    dv = max_vel * period
                    v = max(last_cmd[k] - dv, min(last_cmd[k] + dv, v))
                target.append(v)
            # 夹爪：手柄行程比例映射（限速平滑）
            ratio = max(0.0, min(1.0, lg / max(handle_max, 1e-6)))
            raw = ratio * grip_max
            if grip_state is None:
                grip_state = raw
            step = grip_slew * period
            grip_state = max(grip_state - step, min(grip_state + step, raw))

            if arm is not None:
                if now - last_hb >= arm._heartbeat_s:
                    arm._send_motionctrl(0x01, 0x01, args.speed)
                    last_hb = now
                arm._send_jointctrl(target)
                if now - last_grip >= 1.0 / max(grip_send_hz, 1.0):
                    last_grip = now
                    try:
                        arm._send_gripper(float(grip_state), 700, 0x01)
                    except Exception:  # noqa: BLE001
                        pass
                st_f = arm.read_state()
                if st_f is not None and st_f.arm_status != 0:
                    print(f"[oneclick] follower arm_status=0x{st_f.arm_status:02X}，停止", flush=True)
                    break
            last_cmd = target

            if arm is not None:
                _st_now = arm.read_state()
                if _st_now is not None:
                    _fq = _np.asarray(_st_now.joints_deg, dtype=float)
                    _err = _fq - _np.asarray(lq, dtype=float)
                    st["err_sum"] += _np.abs(_err)
                    st["err_max"] = _np.maximum(st["err_max"], _np.abs(_err))
                    st["err_n"] += 1
                    st["foll_min"] = _np.minimum(st["foll_min"], _fq)
                    st["foll_max"] = _np.maximum(st["foll_max"], _fq)
                    if _st_now.gripper_mm is not None:
                        st["grip_min"] = min(st["grip_min"], _st_now.gripper_mm)
                        st["grip_max"] = max(st["grip_max"], _st_now.gripper_mm)
                st["lead_min"] = _np.minimum(st["lead_min"], _np.asarray(lq, dtype=float))
                st["lead_max"] = _np.maximum(st["lead_max"], _np.asarray(lq, dtype=float))

            if ep_fh is not None:
                st_f = arm.read_state() if arm is not None else None
                ep_fh.write(json.dumps({
                    "t": round(now - t0, 4),
                    "leader_q": [round(v, 3) for v in lq],
                    "leader_g": round(lg, 2),
                    "cmd_q": [round(v, 3) for v in target],
                    "follower_q": ([round(v, 3) for v in st_f.joints_deg] if st_f else None),
                    "follower_g": (st_f.gripper_mm if st_f else None),
                    "gripper_cmd": round(grip_state, 2),
                }, ensure_ascii=False) + "\n")
                ep_n += 1
            n += 1
            if n % int(max(args.command_hz, 30)) == 0:
                fq = arm.read_state().joints_deg if arm is not None else lq
                err = " ".join(f"{a - b:+5.1f}" for a, b in zip(fq, lq))
                print(f"[oneclick] {n / max(1e-6, now - t0):5.1f}Hz 集{ep_index} "
                      f"{ep_n}帧 | 跟随误差(deg): {err}", flush=True)
            nxt += period
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.perf_counter()
    except KeyboardInterrupt:
        print("\n[oneclick] 手动结束")
    finally:
        summary = {"samples": n, "duration_s": round(time.monotonic() - t0, 2)}
        if ep_fh is not None:
            close_ep(ep_fh, ep_path, ep_index, ep_start, ep_n)
        if cam is not None:
            cam.stop()
            summary["camera_frames"] = cam.frames
        if meta_path:
            rec_meta["summary"] = summary
            rec_meta["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(rec_meta, mf, ensure_ascii=False, indent=2)
            _report = {
                "session": os.path.basename(sess_dir),
                "started_at": rec_meta.get("started_at"),
                "finished_at": rec_meta.get("finished_at"),
                "summary": summary,
                "episodes": rec_meta.get("episodes", []),
                "config_sha256": hashlib.sha256(
                    open(DEFAULT_CFG, "rb").read()).hexdigest()[:16],
            }
            with open(os.path.join(sess_dir, "report.json"), "w", encoding="utf-8") as rf:
                json.dump(_report, rf, ensure_ascii=False, indent=2)
        if zg_proc is not None:
            try:
                zg_proc.terminate()
                zg_proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                try:
                    zg_proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        if zg_log is not None:
            try:
                zg_log.close()
            except Exception:  # noqa: BLE001
                pass
        if arm is not None:
            try:
                arm.standby()
            except Exception:  # noqa: BLE001
                pass
            arm.close(standby=False)
        print(f"[oneclick] 结束：{json.dumps(summary, ensure_ascii=False)}")
        if sess_dir:
            print(f"[oneclick] 数据目录：{sess_dir}（episode_*.jsonl + meta.json）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
