#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RynnBrain(大脑) + π0.5(小脑) + SenseNova-RoboRSI(harness) 真机闭环。

架构：
  ┌ RynnBrain 9B（mio:18902）
  │   /ask    : 看图 + 任务 → 给出分步计划（自然语言）
  │   /locate : 看图 + 描述 → 目标像素框（供 look/pick 用）
  ▼
  ┌ SenseNova harness（wjh，benchmarks/piper_real）
  │   skills: look / pick / place / home / verify / vla_step
  │   安全层：工作空间 / TCP 防撞 / 关节限位 / 步长
  ▼
  ┌ π0.5（wjh:8000，作为小脑执行 vla_step）

用法：
  python3 tools/rynn_brain_run.py --task "put the two medicine boxes into the basket" \
      --objects "the white medicine box" --max-steps 12
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/wjh/SenseNova-RoboRSI")
sys.path.insert(0, "/home/wjh/handeye_calibration")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

RYNN_URL = "http://127.0.0.1:18902"


def rynn_call(path: str, payload: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(
        RYNN_URL + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def b64_of(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return base64.b64encode(buf.tobytes()).decode()


def rynn_plan(bgr: np.ndarray, task: str) -> str:
    """大脑：让 RynnBrain 给出分步计划（官方推荐的英文问法）。"""
    question = (
        f"You control a robot arm above a table. Task: {task}. "
        "Give 5 short numbered steps and say explicitly when the gripper closes and opens."
    )
    out = rynn_call("/ask", {"image_b64": b64_of(bgr), "question": question,
                             "max_new_tokens": 200})
    text = (out.get("text") or "").strip()
    # 截断复读：官方文档提示模型会在第一个空行 / "You control" / "assistant" 处复读
    for marker in ("\n\n", "You control", "assistant", "<|"):
        idx = text.find(marker)
        if idx > 0:
            text = text[:idx]
    return text


def rynn_locate(bgr: np.ndarray, desc: str) -> list[int] | None:
    out = rynn_call("/locate", {"image_b64": b64_of(bgr), "description": desc})
    box = out.get("box")
    if not isinstance(box, list) or len(box) != 4:
        return None
    return [int(v) for v in box]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="put the two medicine boxes into the basket")
    ap.add_argument("--objects", default="the white medicine box")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--vla-loop", action="store_true",
                    help="纯 VLA 架构：大脑给 prompt -> π0.5 执行 -> 再问大脑（不用几何感知）")
    ap.add_argument("--no-vla", action="store_true",
                    help="计划里不插入 vla_step（π0.5 零样本会乱动，先保任务成功率）")
    ap.add_argument("--episode-id", default="")
    a = ap.parse_args()

    from benchmarks.piper_real.benchmark_service import (
        make_piper_real_benchmark, make_task)
    from benchmarks.piper_real import vla as vla_bridge
    import dataclasses

    # 让 look/pick 用 RynnBrain 定位我们的物体（框架内部用该 env）
    import os
    os.environ.setdefault("PIPER_RYNN_DESCRIPTION", a.objects)

    provider = make_piper_real_benchmark()
    base_task = provider.tasks()[0]
    try:                                  # pydantic 模型
        task = base_task.model_copy(update={"instruction": a.task})
    except Exception:                     # 普通 dataclass / 其它
        try:
            task = dataclasses.replace(base_task, instruction=a.task)
        except Exception:
            base_task.instruction = a.task
            task = base_task
    ep = a.episode_id or f"rynn-{int(time.time())}"
    log: dict = {"episode": ep, "task": a.task, "steps": [], "ok": False}
    print("== 启动 episode ==", flush=True)
    from pathlib import Path as _P
    ep_dir = _P("/home/wjh/handeye_calibration/debug/rynn_brain") / ep
    ep_dir.mkdir(parents=True, exist_ok=True)
    adapter = provider.create_adapter(ep_dir, None)
    start = adapter.start(task, ep)
    print("start:", json.dumps(getattr(start, "observation", None) and
                               getattr(start.observation, "native", {}), ensure_ascii=False)[:300],
          flush=True)

    if a.vla_loop:
        # ---------------- 纯 VLA 架构：大脑 prompt -> π0.5 执行 -> 观察 ----------------
        print("== 纯 VLA 循环（大脑 prompt → π0.5 → 执行 → 再问大脑）==", flush=True)
        from types import SimpleNamespace
        import os as _os
        for i in range(a.max_steps):
            frame = adapter.cam.read(timeout=3.0)
            if frame is None:
                print("相机无帧"); break
            bgr = frame[0]
            # 大脑：给定任务与当前画面，给出"下一步子目标"作为 prompt
            question = (f"You control a robot arm above a table. Overall task: {a.task}. "
                        "Look at the image and give the NEXT single sub-goal as one short "
                        "imperative sentence (e.g. 'move towards the medicine box').")
            out = rynn_call("/ask", {"image_b64": b64_of(bgr), "question": question,
                                     "max_new_tokens": 64})
            prompt = (out.get("text") or "").strip().split("\n")[0][:120]
            if not prompt:
                prompt = a.task
            print(f"[{i}] 大脑 prompt: {prompt}", flush=True)
            try:
                action = SimpleNamespace(primitive="vla_step", step_index=i,
                                         data={"primitive": "vla_step", "prompt": prompt})
                res = adapter.step(action)
                obs = getattr(res, "observation", None)
                nat = getattr(obs, "data", {}) or {}
                log["steps"].append({"i": i, "primitive": "vla_step", "prompt": prompt,
                                     "terminated": getattr(res, "terminated", False),
                                     "arm": nat.get("arm")})
                print(f"     π0.5 执行后: {json.dumps(nat.get('arm', {}), ensure_ascii=False)[:200]}",
                      flush=True)
                if getattr(res, "terminated", False):
                    break
            except Exception as exc:  # noqa: BLE001
                print(f"     vla_step 失败: {str(exc)[:160]}", flush=True)
                log["steps"].append({"i": i, "error": str(exc)[:300]})
                break
        try:
            adapter.stop(SimpleNamespace(episode_id=ep, step_index=len(log["steps"]),
                                         reason="vla-loop-done"))
        except Exception:
            pass
        out_dir = Path("/home/wjh/handeye_calibration/debug/rynn_brain")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{ep}.json").write_text(
            json.dumps(log, ensure_ascii=False, indent=1, default=str))
        print("完成:", json.dumps({"steps": len(log["steps"]),
                                   "log": str(out_dir / (ep + '.json'))}, ensure_ascii=False))
        return 0

    # 取第一帧图给大脑
    frame = adapter.cam.read(timeout=3.0)
    if frame is None:
        print("相机无帧"); return 2
    bgr0 = frame[0]
    print("== 大脑(RynnBrain)规划 ==", flush=True)
    plan = rynn_plan(bgr0, a.task)
    print("计划:\n" + plan, flush=True)
    boxes = {"object": rynn_locate(bgr0, a.objects),
             "basket": rynn_locate(bgr0, "the basket")}
    print("定位:", boxes, flush=True)
    log["plan"] = plan
    log["boxes"] = boxes

    # 计划 → 技能序列（关键词映射）
    seq: list[str] = ["look"]
    low = plan.lower()
    for line in low.splitlines():
        if any(k in line for k in ("grasp", "pick up", "close")):
            seq.append("pick")
        elif any(k in line for k in ("place", "release", "drop", "open")):
            seq.append("place")
        elif any(k in line for k in ("move", "move to", "approach", "reach")):
            seq.append("vla_step")
    if a.no_vla:
        seq = [p for p in seq if p != "vla_step"]
        if "pick" not in seq:
            seq.insert(1, "pick")
        if "place" not in seq:
            seq.append("place")
    seq = seq[: max(1, a.max_steps)]
    print("执行序列:", seq, flush=True)

    from types import SimpleNamespace

    for i, prim in enumerate(seq):
        try:
            action = SimpleNamespace(primitive=prim, step_index=i,
                                     data={"primitive": prim})
            res = adapter.step(action)
            obs = getattr(res, "observation", None)
            native = getattr(obs, "data", None)
            if native is None:
                native = getattr(obs, "native", {})
            native_json = json.dumps(native, ensure_ascii=False, default=str)
            log["steps"].append({"i": i, "primitive": prim,
                                 "terminated": getattr(res, "terminated", None),
                                 "native": native_json[:2000]})
            print(f"[{i}] {prim}: terminated={getattr(res,'terminated',None)} "
                  f"native={json.dumps(native, ensure_ascii=False, default=str)[:200]}", flush=True)
            if getattr(res, "terminated", False):
                log["ok"] = True
                break
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            log["steps"].append({"i": i, "primitive": prim, "error": str(exc)[:300]})
            print(f"[{i}] {prim}: 失败 {str(exc)[:160]}", flush=True)
            break

    try:
        adapter.stop(SimpleNamespace(episode_id=ep, step_index=len(seq), reason="done"))
    except Exception:
        pass
    out = Path("/home/wjh/handeye_calibration/debug/rynn_brain")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{ep}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str))
    print("完成:", json.dumps({"ok": log["ok"], "steps": len(log["steps"]),
                               "log": str(out / (ep + '.json'))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
