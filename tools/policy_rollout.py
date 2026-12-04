#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""π0.5 zero-shot 闭环 rollout（真机，带双相机录像）。

循环：腕部拍图 + 机械臂状态 → π0.5 推理 → 解码（带步长/角度限幅）→ 安全层执行 → 重复。
每步都要过 robot/safety.py 的工作空间/TCP/关节限位校验。

用法：
  PIPER_VLA_BACKEND=openpi_ws PIPER_VLA_URL=ws://127.0.0.1:8000 \
  PIPER_ALLOWED_CAN=can0,can1 \
  python3 tools/policy_rollout.py --steps 12 --horizon 4 --speed 8
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/home/wjh/handeye_calibration")
sys.path.insert(0, "/home/wjh/SenseNova-RoboRSI")

import numpy as np  # noqa: E402
import cv2  # noqa: E402

from drivers.depth_camera import DepthCamera  # noqa: E402
from robot import PiperCommander, recover_joint_limits  # noqa: E402
from benchmarks.piper_real import vla as vla_bridge  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import droid_adapter  # noqa: E402


class WristGrabber(threading.Thread):
    """独占腕部相机连续采帧，提供"最新帧"并推给写视频队列。"""

    def __init__(self, serial: str):
        super().__init__(daemon=True)
        self.serial = serial
        self.stop_flag = threading.Event()
        self.latest = None
        self.lock = threading.Lock()
        self.error = None
        self.cam = None
        self.consumers = []      # QueueWriter 列表

    def run(self):
        try:
            self.cam = DepthCamera(640, 480, 30, serial=self.serial)
            self.cam.start()
            while not self.stop_flag.is_set():
                r = self.cam.read(timeout=1.0)
                if r is None:
                    continue
                bgr = r[0]
                with self.lock:
                    self.latest = bgr
                for c in self.consumers:
                    c.push(bgr)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"

    def grab(self, timeout_s: float = 2.0):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            with self.lock:
                if self.latest is not None:
                    return self.latest.copy()
            time.sleep(0.03)
        return None

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=8)
        if self.cam is not None:
            try:
                self.cam.stop()
            except Exception:
                pass


class QueueWriter(threading.Thread):
    """从队列取帧写 mp4（腕部相机由主线程提供帧，避免重复打开设备）。"""

    def __init__(self, path: Path, label: str, fps: int = 12):
        super().__init__(daemon=True)
        import queue
        self.q: "queue.Queue" = queue.Queue(maxsize=240)
        self.path, self.label, self.fps = path, label, fps
        self.stop_flag = threading.Event()
        self.frames = 0

    def push(self, bgr):
        try:
            self.q.put_nowait(bgr)
        except Exception:
            pass

    def run(self):
        w = None
        while not self.stop_flag.is_set() or not self.q.empty():
            try:
                bgr = self.q.get(timeout=0.5)
            except Exception:
                continue
            fr = bgr.copy()
            cv2.putText(fr, f"{self.label} {time.strftime('%H:%M:%S')}", (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if w is None:
                h, wd = fr.shape[:2]
                w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (wd, h))
            w.write(fr)
            self.frames += 1
        if w is not None:
            w.release()

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=8)


class Recorder(threading.Thread):
    def __init__(self, serial: str, path: Path, label: str):
        super().__init__(daemon=True)
        self.serial, self.path, self.label = serial, path, label
        self.stop_flag = threading.Event()
        self.frames = 0
        self.error = None
        self.latest = None      # 供观测使用（第三视角图）

    def run(self):
        try:
            from drivers.orbbec_camera import OrbbecCamera
            cam = OrbbecCamera(width=640, height=480, fps=30, serial=self.serial)
            cam.start()
            w = None
            try:
                while not self.stop_flag.is_set():
                    f = cam.read(timeout=1.0)
                    if f is None:
                        continue
                    bgr = f.bgr.copy()
                    self.latest = bgr
                    cv2.putText(bgr, f"{self.label} {time.strftime('%H:%M:%S')}", (10, 26),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if w is None:
                        h, wd = bgr.shape[:2]
                        w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (wd, h))
                    w.write(bgr)
                    self.frames += 1
            finally:
                if w is not None:
                    w.release()
                cam.stop()
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=6)


def _infer_with_obs(backend, obs) -> np.ndarray:
    """直接向 openpi 服务发送规范观测（绕过框架里写死的 observation 构造）。"""
    from benchmarks.piper_real import vla_msgpack as _vm  # noqa: F401

    if backend.name != "openpi_ws":
        # 非 openpi 后端：退化为框架默认路径
        raise RuntimeError(f"后端 {backend.name} 不支持自定义观测")
    backend._connect() if backend._ws is None else None
    backend._ws.send(backend._packer.pack(obs))
    resp = backend._ws.recv()
    if isinstance(resp, str):
        raise RuntimeError("policy server error: " + resp[:200])
    data = _vm.unpackb(resp)
    acts = np.asarray(data.get("actions"))
    if acts.ndim == 1:
        acts = acts[None, :]
    return acts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12, help="推理-执行循环次数")
    ap.add_argument("--horizon", type=int, default=4, help="每次推理执行多少步")
    ap.add_argument("--speed", type=int, default=8)
    ap.add_argument("--instruction", default="put the medicine box into the basket")
    ap.add_argument("--out-dir", default="/home/wjh/handeye_calibration/debug/policy_zs")
    ap.add_argument("--dry-run", action="store_true", help="只推理+解码，不动机械臂")
    ap.add_argument("--pace-scale", type=float, default=0.0,
                    help="动作频率补偿系数；0=自动(按实测执行周期)，1=不放大")
    ap.add_argument("--wrist-serial", default="CC1Z862006E")
    ap.add_argument("--ext-serial", default="CC1V862001H")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    backend = vla_bridge.build_backend()
    if backend is None:
        print(json.dumps({"ok": False, "error": "VLA backend 未配置（PIPER_VLA_BACKEND）"}))
        return 2
    print("backend:", backend.describe(), flush=True)

    wr_w = QueueWriter(out / "wrist.mp4", "WRIST")
    wr_w.start()
    rec_e = Recorder(a.ext_serial, out / "ext.mp4", "EXT")
    rec_e.start()
    time.sleep(1.0)

    grabber = WristGrabber(a.wrist_serial)
    grabber.consumers.append(wr_w)
    grabber.start()
    time.sleep(1.0)
    cmd = PiperCommander(config="/home/wjh/handeye_calibration/configs/robot_control.yaml", can="can1")

    class _FakeState:
        """dry-run 用：假定机械臂停在观察位。"""
        joints_deg = [2.0, -2.0, 2.0, 36.0, 1.0, 2.0]
        gripper_mm = 69.3
        x_mm, y_mm, z_mm = 350.0, 0.0, 430.0
        rx_deg, ry_deg, rz_deg = -149.3, -2.2, -93.3
    log = {"instruction": a.instruction, "steps": [], "ok": True}
    _last_dt = 0.0
    try:
        if not a.dry_run:
            cmd.connect()
            cmd.reset_abort()
            cmd.enable()
        if not a.dry_run:
            try:
                recover_joint_limits(cmd, speed=5)
            except Exception:
                pass
            cmd.hold(seconds=0.3, speed=8)
        st0 = cmd.read_state() if not a.dry_run else _FakeState()
        j = list(st0.joints_deg)
        # 关键：j4/j5 余量不足时策略很容易把关节顶到 ±90 硬件限位（0x04 锁）
        if abs(j[3]) > 70.0 or abs(j[4]) > 70.0:
            raise RuntimeError(
                f"关节余量不足：j4={j[3]:.1f}° j5={j[4]:.1f}°（要求 |·|<=70°）。"
                "请先执行 tools/robot_ops.py park --x 260 --y 0 --z 230 把姿态摆到限位余量大的位置再跑。")
        print("关节余量检查: j4=%.1f j5=%.1f OK" % (j[3], j[4]), flush=True)
        if not a.dry_run:
            cmd.gripper(100.0, effort=400)

        for i in range(a.steps):
            st = _FakeState() if a.dry_run else cmd.read_state()
            bgr = grabber.grab(timeout_s=2.0)
            if bgr is None:
                log["steps"].append({"i": i, "error": "camera timeout"})
                break
            ext_bgr = rec_e.latest
            obs = droid_adapter.build_droid_obs(bgr, ext_bgr, st, a.instruction)
            t0 = time.time()
            try:
                chunk = _infer_with_obs(backend, obs)
            except Exception as exc:  # noqa: BLE001
                log["steps"].append({"i": i, "error": f"infer: {exc}"})
                log["ok"] = False
                break
            # 控制频率补偿：策略按 ~15Hz；我们执行更慢时按实际周期放大增量
            if a.pace_scale > 0:
                pace = a.pace_scale
            else:
                pace = float(np.clip(15.0 * _last_dt, 1.0, 6.0)) if _last_dt else 1.0
            actions = droid_adapter.decode_droid_actions(chunk, pace_scale=pace)
            # 把单步"合成旋转"压到 1.5° 以内，避免逼近关节硬件限位
            for _a in actions:
                _rot = np.array([_a["drx"], _a["dry"], _a["drz"]], dtype=float)
                _n = float(np.linalg.norm(_rot))
                if _n > 1.5:
                    _a["drx"], _a["dry"], _a["drz"] = (_rot * (1.5 / _n)).tolist()
            # 逐动作执行，每步后监控 j4/j5，接近 ±90 硬件限位立即停（0x04=电机断电=掉臂）
            res = {}
            _t_exec0 = time.time()
            for _act in actions[: (a.horizon if not a.dry_run else 0)]:
                res = vla_bridge.execute_actions(cmd, [_act], speed=a.speed, horizon=1)
                _sj = list(cmd.read_state().joints_deg)
                if abs(_sj[3]) > 78.0 or abs(_sj[4]) > 78.0:
                    raise RuntimeError(
                        "j4/j5 逼近硬件限位（j4=%.1f j5=%.1f）→ 立即停止，避免 0x04 断电掉臂"
                        % (_sj[3], _sj[4]))
            if actions[: a.horizon]:
                _last_dt = (time.time() - _t_exec0) / max(1, len(actions[: a.horizon]))
            st2 = _FakeState() if a.dry_run else cmd.read_state()
            rec = {
                "i": i, "infer_s": round(time.time() - t0, 2),
                "pose_before": [round(st.x_mm, 1), round(st.y_mm, 1), round(st.z_mm, 1)],
                "pose_after": [round(st2.x_mm, 1), round(st2.y_mm, 1), round(st2.z_mm, 1)],
                "gripper": round(st2.gripper_mm or -1, 1),
                "actions_head": actions[:2],
                "exec": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()},
            }
            log["steps"].append(rec)
            print(json.dumps(rec, ensure_ascii=False)[:400], flush=True)
            cv2.imwrite(str(out / f"step_{i:02d}.jpg"), bgr)
            # 保持安全：若越界/限位异常会抛异常 → 交由外层处理
        _fs = _FakeState() if a.dry_run else cmd.read_state()
        log["final_pose"] = [round(v, 1) for v in (_fs.x_mm, _fs.y_mm, _fs.z_mm)]
    except Exception as exc:  # noqa: BLE001
        log["ok"] = False
        log["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            grabber.stop()
        except Exception:
            pass
        if not a.dry_run:
            try:
                cmd.close(standby=False)   # 保持使能，不失能
            except Exception:
                pass
        wr_w.stop(); rec_e.stop()

    (out / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(json.dumps({"ok": log.get("ok"), "steps": len(log["steps"]),
                      "wrist_frames": wr_w.frames, "ext_frames": rec_e.frames,
                      "out": str(out)}, ensure_ascii=False))
    return 0 if log.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
