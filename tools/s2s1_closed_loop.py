#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""快慢双系统闭环（依据 SenseNova《Has GPT-6-Astra Achieved Embodied Intelligence?》§3.1 的 harness 消融配置）

System 2（慢，DeepSeek 视觉推理）↔ System 1（快，π0.5 VLA）

每轮：
  1. 采集腕部 RGB-D + 第三视角 RGB，读机械臂状态
  2. π0.5 推理 → 动作 chunk（15 步 × 8 维，DROID 规范）
  3. 解码为候选 EEF 增量（毫米/度）——即论文里的 "convert to EEF motions via FK"
  4. **System 2 审核**前 L 步（默认 L=4）：approve / modify(scale) / reject
  5. 执行获批动作（经 robot/safety.py 的工作空间/TCP/关节限位校验）
  6. 观察 → 下一轮；System 2 可随时宣布完成

用法：
  python3 tools/s2s1_closed_loop.py --task "put the medicine box into the basket" \
      --rounds 20 --review-horizon 4 --out-dir debug/s2s1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/wjh/handeye_calibration")
sys.path.insert(0, "/home/wjh/SenseNova-RoboRSI")
sys.path.insert(0, "/home/wjh/handeye_calibration/tools")

import numpy as np  # noqa: E402
import cv2  # noqa: E402

from robot import PiperCommander  # noqa: E402
from drivers.depth_camera import DepthCamera  # noqa: E402
from drivers.orbbec_camera import OrbbecCamera  # noqa: E402
from benchmarks.piper_real import vla as vla_bridge  # noqa: E402
import droid_adapter  # noqa: E402


# ---------------------------------------------------------------- System 2
S2_SYSTEM = (
    "You are the high-level reasoner (System 2) supervising a low-level VLA policy "
    "on a PiPER X arm. The VLA proposes end-effector deltas (mm and degrees per step). "
    "You see the current wrist-camera image and the robot state. For each proposal you "
    "must decide whether to approve it, modify it (scale factor), or reject it.\n"
    "Rules:\n"
    "- The basket is the target container; medicine boxes are the objects to move.\n"
    "- Prefer small, downward-then-close motions when the gripper is above an object.\n"
    "- Reject motions that go up/away from the objects, rotate the wrist excessively, "
    "or would exceed the workspace (x,y in [-550,550] mm, z in [110,560] mm).\n"
    "- If the object already appears inside the basket, reply done=true.\n"
    "Reply ONLY with compact JSON: "
    '{"decision":"approve|modify|reject","scale":<float 0.2-2.0>,"done":<bool>,"reason":"<short>"}'
)


class System2:
    def __init__(self, model: str | None = None, timeout: float = 60.0):
        from openai import OpenAI

        key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base = os.environ.get("DEEPSEEK_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        if not key:
            raise RuntimeError("缺少 DEEPSEEK_API_KEY（source ~/.config/roborsi/deepseek.env）")
        self.client = OpenAI(api_key=key, base_url=base, timeout=timeout)
        self.model = model or os.environ.get("S2_MODEL", "deepseek-chat")
        self.calls = 0
        self.in_tokens = 0
        self.out_tokens = 0

    def review(self, bgr: np.ndarray, context: str) -> dict:
        import base64

        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        img_b64 = base64.b64encode(buf.tobytes()).decode()
        t0 = time.time()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": S2_SYSTEM},
                {"role": "user", "content": [
                    {"type": "text", "text": context},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ]},
            ],
            temperature=0.0,
            max_tokens=400,
        )
        self.calls += 1
        if getattr(resp, "usage", None):
            self.in_tokens += resp.usage.prompt_tokens or 0
            self.out_tokens += resp.usage.completion_tokens or 0
        text = (resp.choices[0].message.content or "").strip()
        # 提取 JSON
        lo, hi = text.find("{"), text.rfind("}")
        if lo >= 0 and hi > lo:
            try:
                return json.loads(text[lo:hi + 1]) | {"latency_s": round(time.time() - t0, 2)}
            except Exception:
                pass
        low = text.lower()
        decision = "reject" if ("reject" in low or "stop" in low) else "approve"
        return {"decision": decision, "scale": 1.0, "done": False,
                "reason": text[:120], "latency_s": round(time.time() - t0, 2), "raw": text}


class System2Rynn:
    """System 2 = RynnBrain 9B (/ask)。它只能输出自然语言，靠关键词解析决策。"""

    def __init__(self, url: str = "http://127.0.0.1:18902", timeout: float = 90.0):
        self.url = url
        self.timeout = timeout
        self.calls = 0
        self.chars = 0

    def review(self, bgr: np.ndarray, context: str) -> dict:
        import base64
        import urllib.request

        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        img_b64 = base64.b64encode(buf.tobytes()).decode()
        question = (
            context
            + "\nAnswer with ONE line only, starting with either APPROVE or REJECT, "
              "then a short reason. Example: 'APPROVE moves toward the box'."
        )
        payload = {"image_b64": img_b64, "question": question, "max_new_tokens": 64}
        t0 = time.time()
        req = urllib.request.Request(self.url + "/ask",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read().decode())
            text = (out.get("text") or "").strip()
        except Exception as exc:  # noqa: BLE001
            return {"decision": "approve", "scale": 1.0, "done": False,
                    "reason": f"rynn unavailable: {exc}"[:120],
                    "latency_s": round(time.time() - t0, 2)}
        self.calls += 1
        self.chars += len(text)
        head = text.split("\n")[0]
        low = head.lower()
        if "reject" in low or low.startswith("no"):
            decision = "reject"
        elif "modify" in low:
            decision = "modify"
        else:
            decision = "approve"
        done = any(k in low for k in ("done", "complete", "finished", "already in"))
        return {"decision": decision, "scale": 1.0, "done": done,
                "reason": head[:160], "latency_s": round(time.time() - t0, 2),
                "raw": text[:300]}


# ---------------------------------------------------------------- helpers
def fmt_actions(actions: list[dict]) -> str:
    rows = []
    for i, a in enumerate(actions):
        rows.append("  step%d: dx=%+.1fmm dy=%+.1fmm dz=%+.1fmm drx=%+.1f deg dry=%+.1f deg drz=%+.1f deg grip=%s mm"
                    % (i, a["dx"], a["dy"], a["dz"], a["drx"], a["dry"], a["drz"],
                       ("CLOSE" if a["gripper_mm"] < 1 else "OPEN")))
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="put the medicine box into the basket")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--review-horizon", type=int, default=4, help="L: System2 一次审核几步")
    ap.add_argument("--max-move-mm", type=float, default=12.0)
    ap.add_argument("--max-move-deg", type=float, default=3.0)
    ap.add_argument("--speed", type=int, default=8)
    ap.add_argument("--out-dir", default="/home/wjh/handeye_calibration/debug/s2s1")
    ap.add_argument("--wrist-serial", default="CC1Z862006E")
    ap.add_argument("--ext-serial", default="CC1V862001H")
    ap.add_argument("--s2-model", default=None)
    ap.add_argument("--s2", default="rynn", choices=("rynn", "deepseek"),
                    help="System 2 后端（默认 rynnbrain）")
    ap.add_argument("--rynn-url", default="http://127.0.0.1:18902")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    backend = vla_bridge.build_backend()
    if backend is None:
        print(json.dumps({"ok": False, "error": "PIPER_VLA_BACKEND 未配置"}))
        return 2
    if a.s2 == "rynn":
        s2 = System2Rynn(url=a.rynn_url)
        print("System 2 = RynnBrain", a.rynn_url, flush=True)
    else:
        s2 = System2(model=a.s2_model)
        print("System 2 = DeepSeek", flush=True)

    cam_w = DepthCamera(640, 480, 30, serial=a.wrist_serial)
    cam_e = OrbbecCamera(width=640, height=480, fps=30, serial=a.ext_serial)
    cam_w.start()
    cam_e.start()
    cmd = PiperCommander(config="/home/wjh/handeye_calibration/configs/robot_control.yaml", can="can1")

    log = {"task": a.task, "rounds": [], "s2_calls": 0, "in_tokens": 0,
           "out_tokens": 0, "ok": False}
    writer = None
    try:
        cmd.connect()
        cmd.enable()
        cmd.hold(seconds=0.3, speed=8)
        cmd.gripper(100.0, effort=400)
        st = cmd.read_state()
        print("初始位姿:", [round(v, 1) for v in (st.x_mm, st.y_mm, st.z_mm)], flush=True)

        for r in range(a.rounds):
            # ---- 1) 观测 ----
            fw = cam_w.read(timeout=2.0)
            fe = cam_e.read(timeout=2.0)
            if fw is None or fe is None:
                log["error"] = "camera timeout"
                break
            wrist_bgr, ext_bgr = fw[0], fe.bgr
            if writer is None:
                writer = cv2.VideoWriter(str(out / "ext.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 6,
                                         (ext_bgr.shape[1], ext_bgr.shape[0]))
            writer.write(ext_bgr)
            st = cmd.read_state()

            # ---- 2) System 1：π0.5 推理 ----
            t0 = time.time()
            obs = droid_adapter.build_droid_obs(wrist_bgr, ext_bgr, st, a.task)
            try:
                if getattr(backend, "_ws", None) is None:
                    backend._connect()
                backend._ws.send(backend._packer.pack(obs))
                from benchmarks.piper_real import vla_msgpack as vm
                chunk = np.asarray(vm.unpackb(backend._ws.recv()).get("actions"))
            except Exception as exc:  # noqa: BLE001
                log["error"] = f"vla: {exc}"
                break
            infer_s = time.time() - t0
            actions = droid_adapter.decode_droid_actions(
                chunk, max_mm=a.max_move_mm, max_deg=a.max_move_deg)
            window = actions[: a.review_horizon]

            # ---- 3) System 2 审核 ----
            ctx = (f"Task: {a.task}\n"
                   f"Current flange pose (mm, deg): x={st.x_mm:.1f} y={st.y_mm:.1f} z={st.z_mm:.1f} "
                   f"rx={st.rx_deg:.1f} ry={st.ry_deg:.1f} rz={st.rz_deg:.1f}; "
                   f"gripper={st.gripper_mm:.1f} mm\n"
                   f"VLA proposes these {len(window)} EEF-delta steps:\n{fmt_actions(window)}\n"
                   f"Decide: approve / modify(scale) / reject / done.")
            verdict = s2.review(ext_bgr, ctx)
            log["s2_calls"] += 1
            log["in_tokens"] = getattr(s2, "in_tokens", 0)
            log["out_tokens"] = getattr(s2, "out_tokens", 0)
            print(f"[{r}] π0.5 {infer_s:.2f}s | S2: {verdict.get('decision')} "
                  f"scale={verdict.get('scale')} done={verdict.get('done')} "
                  f"({verdict.get('latency_s')}s) {str(verdict.get('reason'))[:70]}", flush=True)

            rec = {"round": r, "infer_s": round(infer_s, 2),
                   "pose_before": [round(v, 1) for v in (st.x_mm, st.y_mm, st.z_mm)],
                   "window": [{k: round(v, 2) for k, v in w.items() if isinstance(v, float)}
                              for w in window],
                   "s2": verdict, "executed": 0}
            if verdict.get("done"):
                rec["executed"] = 0
                log["rounds"].append(rec)
                log["ok"] = True
                break
            if verdict.get("decision") == "reject":
                log["rounds"].append(rec)
                time.sleep(0.4)
                continue
            scale = float(verdict.get("scale") or 1.0)
            scale = max(0.2, min(2.0, scale))
            n_exec = 0
            for act in window:
                target = (st.x_mm + act["dx"] * scale,
                          st.y_mm + act["dy"] * scale,
                          st.z_mm + act["dz"] * scale,
                          st.rx_deg + act["drx"] * scale,
                          st.ry_deg + act["dry"] * scale,
                          st.rz_deg + act["drz"] * scale)
                try:
                    cmd.reset_abort()
                    cmd.move_pose_servo(*target, speed_percent=a.speed)
                    n_exec += 1
                    # 夹爪指令
                    g = act["gripper_mm"]
                    if g < 1.0 and (cmd.read_state().gripper_mm or 0) > 5:
                        try:
                            cmd.gripper(0.0, effort=400)
                        except Exception:  # noqa: BLE001
                            pass
                    elif g > 1.0 and (cmd.read_state().gripper_mm or 0) < 5:
                        cmd.gripper(100.0, effort=400)
                    st = cmd.read_state()
                    # 关节余量监控
                    if abs(st.joints_deg[3]) > 78 or abs(st.joints_deg[4]) > 78:
                        raise RuntimeError("j4/j5 逼近硬件限位，停止")
                except Exception as exc:  # noqa: BLE001
                    rec["exec_error"] = str(exc)[:160]
                    break
            rec["executed"] = n_exec
            rec["pose_after"] = [round(v, 1) for v in
                                 (cmd.read_state().x_mm, cmd.read_state().y_mm, cmd.read_state().z_mm)]
            log["rounds"].append(rec)
            print(f"      执行 {n_exec}/{len(window)} 步 → 位姿 {rec['pose_after']}", flush=True)
    finally:
        for c in (cam_w, cam_e):
            try:
                c.stop()
            except Exception:  # noqa: BLE001
                pass
        if writer is not None:
            writer.release()
        try:
            cmd.close(standby=False)
        except Exception:  # noqa: BLE001
            pass

    (out / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(json.dumps({"rounds": len(log["rounds"]), "s2_calls": log["s2_calls"],
                      "ok": log.get("ok"), "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
