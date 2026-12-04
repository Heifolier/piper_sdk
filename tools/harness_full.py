#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""快慢双系统 harness（严格复现 SenseNova《Has GPT-6-Astra Achieved Embodied Intelligence?》§3.1 + §2.2）

组件
----
System 2 = RynnBrain 9B（/ask 推理 + /locate 定位），持有 ICL 知识包，并且**可以调用工具**
System 1 = π0.5（VLA，提议 EEF 动作 chunk；System 2 审核后执行）
ICL 知识包 = configs/icl_package_piper.json（由我们此前成功的真机轨迹整理：任务指引 / 运动参考 / 检查 / 恢复）

每轮
----
1. 采集腕部 + 第三视角图像，读机械臂状态
2. π0.5 推理 → 动作 chunk → 解码 EEF 增量（毫米/度）
3. System 2 读 ICL 包 + 当前画面 + 位姿 + 提案，输出一行决策：
   APPROVE          → 执行 VLA 提案
   REJECT           → 跳过本轮 VLA
   TOOL <name> args → 调用工具（look / locate / move_to / descend / lift / close / open / place_basket / done）
4. 执行 → 观察 → 下一轮

用法
----
  python3 tools/harness_full.py --task "put the medicine box into the basket" --rounds 20
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/wjh/handeye_calibration")
sys.path.insert(0, "/home/wjh/SenseNova-RoboRSI")
sys.path.insert(0, "/home/wjh/handeye_calibration/tools")

import numpy as np  # noqa: E402
import cv2  # noqa: E402
import yaml  # noqa: E402

from robot import PiperCommander  # noqa: E402
from drivers.depth_camera import DepthCamera  # noqa: E402
from drivers.orbbec_camera import OrbbecCamera  # noqa: E402
from vision.geometry import load_handeye, robot_state_to_base  # noqa: E402
from benchmarks.piper_real import vla as vla_bridge  # noqa: E402
import droid_adapter  # noqa: E402

ROOT = Path("/home/wjh/handeye_calibration")
RYNN_URL = os.environ.get("PIPER_RYNN_URL", "http://127.0.0.1:18902")


# --------------------------------------------------------------------- utils
def rynn_call(path: str, payload: dict, timeout: float = 90.0) -> dict:
    req = urllib.request.Request(RYNN_URL + path,
                                data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def b64_jpg(bgr: np.ndarray, q: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return base64.b64encode(buf.tobytes()).decode()


def rpy_zyx(rx, ry, rz):
    rx, ry, rz = [np.radians(v) for v in (rx, ry, rz)]
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class Harness:
    def __init__(self, args):
        self.a = args
        self.pkg = json.loads((ROOT / "configs" / "icl_package_piper.json").read_text())
        self.table_z = float(self.pkg["meta"]["table_z_mm"]) / 1000.0
        self.tool = yaml.safe_load((ROOT / "configs" / "tool_offset.yaml").read_text())
        self.t_E = np.asarray(self.tool["tool_offset_end_mm"], float) / 1000.0
        self.grasp_rpy = tuple(float(v) for v in self.tool.get(
            "grasp_rpy_deg", (-149.3, -2.2, -93.3)))
        self.R_grasp = rpy_zyx(*self.grasp_rpy)
        self.T_EC = load_handeye(str(ROOT / "results" / "handeye.yaml"))
        _ext = yaml.safe_load((ROOT / "results" / "extrinsic_third.yaml").read_text())
        self.T_BC2 = np.asarray(_ext["T_B_C2"], np.float64)   # 第三视角相机 → 基座
        self.T_BG = np.asarray(_ext["T_B_G"], np.float64)     # 标定板（桌面）→ 基座
        self.T_GB = np.linalg.inv(self.T_BG)
        self.ext_intr = None
        self.s2_calls = 0
        self.s2_latency = []
        self.s1_calls = 0
        self.tool_calls: dict[str, int] = {}
        self.backend = vla_bridge.build_backend()
        self.cam_w = DepthCamera(640, 480, 30, serial=args.wrist_serial)
        self.cam_e = OrbbecCamera(width=640, height=480, fps=30, serial=args.ext_serial)
        self.cmd = PiperCommander(config=str(ROOT / "configs" / "robot_control.yaml"), can="can1")
        self.writer = None
        self.log: list[dict] = []

    # ------------------------------------------------------------- start/stop
    def start(self):
        self.cam_w.start()
        self.cam_e.start()
        self.cmd.connect()
        self.cmd.enable()
        self.cmd.hold(seconds=0.3, speed=8)
        self.cmd.gripper(100.0, effort=400)

    def stop(self):
        for c in (self.cam_w, self.cam_e):
            try:
                c.stop()
            except Exception:  # noqa: BLE001
                pass
        if self.writer is not None:
            self.writer.release()
        try:
            self.cmd.close(standby=False)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------- perception
    def observe(self):
        fw = self.cam_w.read(timeout=2.0)
        fe = self.cam_e.read(timeout=2.0)
        if fw is None or fe is None:
            raise RuntimeError("camera timeout")
        wrist, ext = fw[0], fe.bgr
        if self.ext_intr is None:
            self.ext_intr = self.cam_e.intrinsics
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.a.out_dir / "ext.mp4"),
                                          cv2.VideoWriter_fourcc(*"mp4v"), 6,
                                          (ext.shape[1], ext.shape[0]))
        self.writer.write(ext)
        st = self.cmd.read_state()
        return wrist, ext, st

    def pixel_to_base(self, u, v, st):
        """像素 → 射线 ∩ 桌面平面 → 基座 XY（不依赖深度）。"""
        from drivers.depth_camera import DepthCamera  # noqa: F401
        intr = getattr(self.cam_w, "intrinsics", None)
        K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]])
        dist = np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3])
        T_BE = robot_state_to_base(st)
        und = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, dist)
        dC = np.array([und[0, 0, 0], und[0, 0, 1], 1.0])
        R_BC = T_BE[:3, :3] @ self.T_EC[:3, :3]
        o_B = T_BE[:3, :3] @ self.T_EC[:3, 3] + T_BE[:3, 3]
        dB = R_BC @ dC
        if abs(dB[2]) < 1e-6:
            return None
        t = (self.table_z - o_B[2]) / dB[2]
        if t <= 0:
            return None
        return o_B + t * dB

    def pixel_to_base_ext(self, u, v):
        """第三视角像素 → 射线 ∩ 标定板平面 → 基座坐标（稳定，全场景可见）。"""
        intr = self.ext_intr
        K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]])
        dist = np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3])
        und = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, dist)
        dC = np.array([und[0, 0, 0], und[0, 0, 1], 1.0])
        dB = self.T_BC2[:3, :3] @ dC
        oB = self.T_BC2[:3, 3]
        dB_G = self.T_GB[:3, :3] @ dB
        oG = self.T_GB[:3, :3] @ oB + self.T_GB[:3, 3]
        if abs(dB_G[2]) < 1e-9:
            return None
        t = -oG[2] / dB_G[2]
        if t <= 0:
            return None
        pG = oG + t * dB_G
        return self.T_BG[:3, :3] @ pG + self.T_BG[:3, 3]

    # ----------------------------------------------------------------- tools
    def t_look(self, desc: str = ""):
        wrist, ext, st = self.observe()
        out = rynn_call("/ask", {"image_b64": b64_jpg(wrist),
                                 "question": "Describe in one short sentence what you see on the table "
                                             "and where the gripper is.",
                                 "max_new_tokens": 64})
        text = (out.get("text") or "").strip().split("\n")[0][:200]
        return {"ok": True, "say": text, "pose": [round(v, 1) for v in (st.x_mm, st.y_mm, st.z_mm)]}

    def t_locate(self, desc: str):
        wrist, ext, st = self.observe()
        # 用第三视角（固定、全场景）定位，比腕部视角稳定
        out = rynn_call("/locate", {"image_b64": b64_jpg(ext), "description": desc})
        box = out.get("box")
        if not isinstance(box, list) or len(box) != 4:
            return {"ok": False, "error": f"locate failed for {desc!r}"}
        u = 0.5 * (box[0] + box[2])
        v = 0.5 * (box[1] + box[3])
        p = self.pixel_to_base_ext(u, v)
        if p is None:
            return {"ok": False, "error": "ray/table intersection failed"}
        return {"ok": True, "box_px": box, "xy_mm": [round(p[0] * 1000, 1), round(p[1] * 1000, 1)],
                "desc": desc}

    def flange_for(self, x_mm, y_mm, z_mm):
        p = np.array([x_mm, y_mm, z_mm]) / 1000.0 - self.R_grasp @ self.t_E
        return [float(v) * 1000.0 for v in p]

    def t_move_to(self, x, y, z, rpy=None):
        rx, ry, rz = rpy or self.grasp_rpy
        self.cmd.reset_abort()
        self.cmd.move_pose_servo(float(x), float(y), float(z), rx, ry, rz,
                                 speed_percent=self.a.speed)
        st = self.cmd.read_state()
        return {"ok": True, "pose": [round(v, 1) for v in (st.x_mm, st.y_mm, st.z_mm)]}

    def t_descend(self, mm: float):
        st = self.cmd.read_state()
        return self.t_move_to(st.x_mm, st.y_mm, max(111.0, st.z_mm - abs(mm)))

    def t_lift(self, mm: float):
        st = self.cmd.read_state()
        return self.t_move_to(st.x_mm, st.y_mm, min(520.0, st.z_mm + abs(mm)))

    def t_close(self):
        z = None
        try:
            self.cmd.gripper(0.0, effort=400)
        except Exception:  # noqa: BLE001  夹住物体会超时
            pass
        time.sleep(0.3)
        st = self.cmd.read_state()
        z = float(st.gripper_mm or 0.0)
        return {"ok": True, "gripper_mm": round(z, 1),
                "grasped": 20.0 <= z <= 65.0}

    def t_open(self):
        self.cmd.gripper(100.0, effort=400)
        return {"ok": True, "gripper_mm": 69.3}

    def t_go_to_box(self, desc: str = "the medicine box"):
        loc = self.t_locate(desc)
        if not loc.get("ok"):
            loc2 = self.t_locate("the white box")
            if not loc2.get("ok"):
                return loc
            loc = loc2
        xy = loc["xy_mm"]
        grasp = self.flange_for(xy[0], xy[1], self.table_z * 1000.0 + 20.0)
        self.t_move_to(grasp[0], grasp[1], 300.0)
        return {"ok": True, "above_box_xy": xy, "flange": [round(v, 1) for v in grasp]}

    def t_grasp_box(self, desc: str = "the medicine box"):
        loc = self.t_locate(desc)
        if not loc.get("ok"):
            loc = self.t_locate("the white box")
            if not loc.get("ok"):
                return loc
        xy = loc["xy_mm"]
        grasp = self.flange_for(xy[0], xy[1], self.table_z * 1000.0 + 20.0)
        self.t_move_to(grasp[0], grasp[1], 220.0)      # 先到上方
        self.t_move_to(*grasp)                          # 下降到抓取高度
        res = self.t_close()
        if not res.get("grasped"):
            self.t_open()
            return {"ok": False, "error": "grasp empty", "gripper_mm": res.get("gripper_mm")}
        st = self.cmd.read_state()
        self.t_move_to(st.x_mm, st.y_mm, min(320.0, st.z_mm + 130.0))   # 抬升
        st2 = self.cmd.read_state()
        return {"ok": True, "gripper_mm": res.get("gripper_mm"),
                "pose": [round(v, 1) for v in (st2.x_mm, st2.y_mm, st2.z_mm)]}

    def t_place_basket(self, xy=None):
        """把物体放到筐里：定位筐 → 移上方 → 释放 → 撤退。"""
        if xy is None:
            loc = self.t_locate("the basket")
            if not loc.get("ok"):
                return loc
            xy = loc["xy_mm"]
        drop = self.flange_for(xy[0], xy[1], self.table_z * 1000.0 + 200.0)
        up = [drop[0], drop[1], 300.0]
        self.t_move_to(*up)
        self.t_move_to(*drop)
        self.t_open()
        time.sleep(0.4)
        st = self.cmd.read_state()
        try:
            self.t_move_to(st.x_mm + 60.0, st.y_mm - 60.0, 380.0)
        except Exception:  # noqa: BLE001
            pass
        return {"ok": True, "placed_at": [round(v, 1) for v in xy]}

    # ------------------------------------------------------------- System 2
    def s2_decide(self, wrist, ext, st, window, proposal_txt):
        pkg = self.pkg
        refs = []
        for r in pkg["motion_references"][:2]:
            refs.append(f"- {r['episode']}: grasp_point={r.get('grasp_point_mm')} "
                        f"flange={r.get('flange_target_mm') or r.get('grasp_flange_mm')} "
                        f"gripper_after_close={r.get('gripper_after_close_mm')} mm")
        ctx = (
            "You are System 2 supervising a PiPER X arm. You have an ICL knowledge package "
            "distilled from previous successful episodes.\n"
            f"TASK: {self.a.task}\n"
            "TASK GUIDANCE:\n" + "\n".join("- " + g for g in pkg["task_guidance"]) + "\n"
            "MOTION REFERENCES:\n" + "\n".join(refs) + "\n"
            "CHECKS:\n" + "\n".join("- " + c for c in pkg["checks"]) + "\n"
            "RECOVERY:\n" + "\n".join("- " + r for r in pkg["recovery"]) + "\n"
            f"ROBOT STATE: x={st.x_mm:.1f} y={st.y_mm:.1f} z={st.z_mm:.1f} "
            f"rx={st.rx_deg:.1f} ry={st.ry_deg:.1f} rz={st.rz_deg:.1f} "
            f"gripper={st.gripper_mm:.1f}mm joints={[round(v,1) for v in st.joints_deg]}\n"
            f"VLA (System 1) PROPOSES these EEF deltas:\n{proposal_txt}\n"
            "YOU MUST CHOOSE EXACTLY ONE option for the next step:\n"
            "  1 = approve and run the VLA proposal\n"
            "  2 = go_to_box   (move the gripper above the medicine box)\n"
            "  3 = grasp_box   (descend, close the gripper, lift the box)\n"
            "  4 = put_in_basket (carry the held box into the basket and release it)\n"
            "  5 = look        (only observe again)\n"
            "  6 = open        (open the gripper)\n"
            "  7 = done        (the task is complete)\n"
            "Choose the most useful option given the current image and state. "
            "Reply with ONLY the single digit 1-7.\n"
        )
        t0 = time.time()
        out = rynn_call("/ask", {"image_b64": b64_jpg(ext), "question": ctx,
                                 "max_new_tokens": 48})
        text = (out.get("text") or "").strip()
        latency = time.time() - t0
        self.s2_calls += 1
        self.s2_latency.append(latency)
        line = text.split("\n")[0].strip()
        up = line.upper()
        menu = {"1": ("approve", None), "2": ("tool", "go_to_box"),
                "3": ("tool", "grasp_box"), "4": ("tool", "place_basket"),
                "5": ("tool", "look"), "6": ("tool", "open"), "7": ("tool", "done")}
        m = re.search(r"[1-7]", line)
        if m:
            kind, tool = menu[m.group(0)]
            return {"kind": kind, "tool": tool, "args": "", "nums": [],
                    "raw": line[:200], "latency_s": round(latency, 2)}
        # 兼容模型直接说工具名
        for name in ("go_to_box", "grasp_box", "place_basket", "look", "open", "done"):
            if name in line.lower():
                return {"kind": "tool", "tool": name, "args": "", "nums": [],
                        "raw": line[:200], "latency_s": round(latency, 2)}
        if "APPROVE" in up or "YES" in up:
            return {"kind": "approve", "raw": line[:200], "latency_s": round(latency, 2)}
        return {"kind": "reject", "raw": line[:200], "latency_s": round(latency, 2)}
        return {"kind": "reject", "raw": line[:200], "latency_s": round(latency, 2)}

    # ------------------------------------------------------------- tool call
    def dispatch_tool(self, name: str, args: str, nums: list[float]):
        self.tool_calls[name] = self.tool_calls.get(name, 0) + 1
        if name == "done":
            return {"ok": True, "done": True}
        if name == "look":
            return self.t_look()
        if name == "go_to_box":
            return self.t_go_to_box()
        if name == "grasp_box":
            return self.t_grasp_box()
        if name == "locate":
            desc = args
            for w in ("locate",):
                desc = desc.replace(w, "")
            return self.t_locate(desc.strip() or "the medicine box")
        if name == "move_to" and len(nums) >= 3:
            return self.t_move_to(nums[0], nums[1], nums[2])
        if name == "descend" and nums:
            return self.t_descend(nums[0])
        if name == "lift" and nums:
            return self.t_lift(nums[0])
        if name == "close":
            return self.t_close()
        if name == "open":
            return self.t_open()
        if name == "place_basket":
            return self.t_place_basket()
        return {"ok": False, "error": f"unknown tool {name!r} args={args!r}"}

    # ------------------------------------------------------------- main loop
    def run(self):
        self.start()
        st0 = self.cmd.read_state()
        print("初始位姿:", [round(v, 1) for v in (st0.x_mm, st0.y_mm, st0.z_mm)], flush=True)
        for r in range(self.a.rounds):
            wrist, ext, st = self.observe()
            # ---- System 1 ----
            t0 = time.time()
            obs = droid_adapter.build_droid_obs(wrist, ext, st, self.a.task)
            if getattr(self.backend, "_ws", None) is None:
                self.backend._connect()
            self.backend._ws.send(self.backend._packer.pack(obs))
            from benchmarks.piper_real import vla_msgpack as vm
            chunk = np.asarray(vm.unpackb(self.backend._ws.recv()).get("actions"))
            infer_s = time.time() - t0
            self.s1_calls += 1
            actions = droid_adapter.decode_droid_actions(chunk, max_mm=self.a.max_move_mm,
                                                         max_deg=self.a.max_move_deg)
            window = actions[: self.a.review_horizon]
            proposal = "\n".join(
                "  step%d: dx=%+.1f dy=%+.1f dz=%+.1f drx=%+.1f dry=%+.1f drz=%+.1f grip=%s"
                % (i, w["dx"], w["dy"], w["dz"], w["drx"], w["dry"], w["drz"],
                   "CLOSE" if w["gripper_mm"] < 1 else "OPEN")
                for i, w in enumerate(window))
            # ---- System 2 ----
            dec = self.s2_decide(wrist, ext, st, window, proposal)
            rec = {"round": r, "s1_infer_s": round(infer_s, 2),
                   "pose": [round(v, 1) for v in (st.x_mm, st.y_mm, st.z_mm)],
                   "gripper": round(float(st.gripper_mm or 0), 1),
                   "s2": dec, "outcome": None}
            print(f"[{r}] π0.5 {infer_s:.2f}s | S2 {dec['kind']}"
                  + (f" {dec.get('tool')} {dec.get('raw','')[:60]}" if dec["kind"] == "tool" else
                     f" ({dec.get('latency_s')}s) {dec.get('raw','')[:60]}")
                  + f" | pose {rec['pose']} grip {rec['gripper']}", flush=True)

            if dec["kind"] == "tool":
                try:
                    res = self.dispatch_tool(dec["tool"], dec["args"], dec["nums"])
                except Exception as exc:  # noqa: BLE001
                    res = {"ok": False, "error": str(exc)[:200]}
                rec["outcome"] = res
                print(f"      tool -> {json.dumps(res, ensure_ascii=False)[:200]}", flush=True)
                if res.get("done") or (dec["tool"] == "done"):
                    self.log.append(rec)
                    return True
                self.log.append(rec)
                continue

            if dec["kind"] == "reject":
                rec["outcome"] = "rejected"
                self.log.append(rec)
                continue

            # approve → 执行窗口
            n = 0
            for act in window:
                s = self.cmd.read_state()
                target = (s.x_mm + act["dx"], s.y_mm + act["dy"], s.z_mm + act["dz"],
                          s.rx_deg + act["drx"], s.ry_deg + act["dry"], s.rz_deg + act["drz"])
                try:
                    self.cmd.reset_abort()
                    self.cmd.move_pose_servo(*target, speed_percent=self.a.speed)
                    n += 1
                    s = self.cmd.read_state()
                    if act["gripper_mm"] < 1.0 and (s.gripper_mm or 0) > 5:
                        try:
                            self.cmd.gripper(0.0, effort=400)
                        except Exception:  # noqa: BLE001
                            pass
                    elif act["gripper_mm"] > 1.0 and (s.gripper_mm or 0) < 5:
                        self.cmd.gripper(100.0, effort=400)
                    if abs(s.joints_deg[3]) > 78 or abs(s.joints_deg[4]) > 78:
                        raise RuntimeError("j4/j5 逼近硬件限位")
                except Exception as exc:  # noqa: BLE001
                    rec["exec_error"] = str(exc)[:160]
                    break
            rec["outcome"] = {"executed": n}
            st2 = self.cmd.read_state()
            print(f"      执行 {n}/{len(window)} 步 → pose "
                  f"{[round(v,1) for v in (st2.x_mm, st2.y_mm, st2.z_mm)]}", flush=True)
            self.log.append(rec)
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="put the medicine box into the basket")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--review-horizon", type=int, default=4)
    ap.add_argument("--max-move-mm", type=float, default=12.0)
    ap.add_argument("--max-move-deg", type=float, default=3.0)
    ap.add_argument("--speed", type=int, default=8)
    ap.add_argument("--out-dir", default="/home/wjh/handeye_calibration/debug/harness_full")
    ap.add_argument("--wrist-serial", default="CC1Z862006E")
    ap.add_argument("--ext-serial", default="CC1V862001H")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    a.out_dir = out

    h = Harness(a)
    t0 = time.time()
    ok = False
    try:
        ok = h.run()
    finally:
        h.stop()
        report = {
            "task": a.task, "rounds": len(h.log), "s2_calls": h.s2_calls,
            "s2_latency_avg_s": round(float(np.mean(h.s2_latency)), 2) if h.s2_latency else None,
            "s1_calls": h.s1_calls, "tool_calls": h.tool_calls,
            "elapsed_s": round(time.time() - t0, 1), "success": ok,
            "steps": h.log,
        }
        (out / "log.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(json.dumps({k: report[k] for k in
                          ("rounds", "s2_calls", "s2_latency_avg_s", "s1_calls",
                           "tool_calls", "elapsed_s", "success")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
