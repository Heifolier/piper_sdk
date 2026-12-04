#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 SenseNova-RoboRSI 标准格式的 ICL context package（论文 §2.2 知识包）。

格式（与 roborsi/agents/context_package.py 一致）：
  <root>/manifest.json
  <root>/payload/...            # 所有被 manifest 声明的文件

用法：
  python3 tools/build_icl_package.py --out ~/SenseNova-RoboRSI/work/icl_piper_package
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path("/home/wjh/handeye_calibration")

TASK_GUIDANCE = """# Task guidance — put the medicine box into the basket

Robot: PiPER X single arm (can1) with a parallel gripper, eye-in-hand DaBai DC1 RGB-D
camera, plus a fixed third-view Orbbec camera.

Objects: one or two white medicine boxes lying flat on a white table; a brown woven
basket on the same table.

Stages (in order):
1. look: observe the scene with the wrist camera (no motion).
2. pick: grasp the medicine box. The skill locates the box (RynnBrain grounding +
   table-plane intersection for white objects), moves above it, descends to the
   grasp height, closes the gripper and lifts.
3. place: carry the held box above the basket and release it at the taught drop
   point.
4. verify: re-observe; the episode ends successfully when pick and place succeeded
   and no box is left on the table.

Recommended order: look -> pick -> place -> verify. Keep the number of actions
minimal. The benchmark never moves blind: if pick reports block_not_detected no
motion was sent, so call look again instead of repeating pick blindly.
"""

MOTION_REFERENCES = """# Motion references (from successful real-robot episodes, 2026-12-04)

Robot constants:
- table plane z = -18 mm (base frame); workspace x,y in [-550, 550] mm, z in [110, 560] mm
- joint soft limits j4, j5 in [-80, 80] deg (hardware latches 0x04 beyond +/-90 deg and cuts motor power)
- tool offset t_E = [-22.3, 33.2, 109.2] mm; grasp orientation RPY = [-149.3, -2.2, -93.3] deg
- gripper travel 0..69.3 mm, grasp effort 0.4 N*m

Successful episode A (two boxes into the basket):
- grasp point (base, mm): [382.5, 166.3, 6.0]
- approach flange: [354.3, 149.9, 300.0]; grasp flange: [354.3, 149.9, 117.6]
- lift flange: [354.3, 149.9, 247.6]; place flange: [435.3, -156.5, 291.6]
- gripper opening after closing: 54.5 mm (box width ~50 mm) => grasp succeeded

Successful episode B (RynnBrain-grounded grasp):
- grasp point: [510.8, 87.8, 18.0]; flange target: [482.6, 71.4, 129.6]
- gripper opening after closing: 30.8 mm => object held

Rule of thumb: grasp height = table z + ~20 mm; approach height = grasp flange + ~150 mm;
transfer height = flange z ~300 mm; drop flange z ~290 mm.
"""

CHECKS_RECOVERY = """# Checks and recovery

Checks:
- Grasp check: gripper opening 20..65 mm after closing means an object is held; below 5 mm means empty.
- Place check: after releasing above the basket, a fresh look no longer shows the box on the table.
- Final check: a wrist-camera look down into the basket shows the box inside.

Recovery:
- Empty grasp (opening < 5 mm): open the gripper, lift 60 mm, look again, then retry pick.
- Box not detected: look again from the current pose; if it still fails, move to a higher pose first.
- Joint approaching its limit: stop and rotate the wrist back before continuing.
- Never continue after arm_status is not 0x00: keep the arm still and report the failure.
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/wjh/SenseNova-RoboRSI/work/icl_piper_package")
    ap.add_argument("--demo-pick", default=str(ROOT / "debug/record_1204b/ext.mp4"))
    a = ap.parse_args()

    out = Path(a.out).expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    payload = out / "payload"
    (payload / "memory").mkdir(parents=True)
    (payload / "images").mkdir(parents=True)

    (payload / "memory" / "task_guidance.md").write_text(TASK_GUIDANCE, encoding="utf-8")
    (payload / "memory" / "motion_references.md").write_text(MOTION_REFERENCES, encoding="utf-8")
    (payload / "memory" / "checks_recovery.md").write_text(CHECKS_RECOVERY, encoding="utf-8")

    # 视觉参考：从我们成功的录像里抽两帧
    import cv2

    vid = Path(a.demo_pick)
    frames = []
    if vid.is_file():
        cap = cv2.VideoCapture(str(vid))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for frac, name in ((0.25, "demo_pick_keyframe.jpg"), (0.75, "demo_place_keyframe.jpg")):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(n * frac)))
            ok, fr = cap.read()
            if ok:
                p = payload / "images" / name
                cv2.imwrite(str(p), fr)
                frames.append(p)
        cap.release()

    files = {}
    for p in sorted(payload.rglob("*")):
        if p.is_file():
            files[p.relative_to(payload).as_posix()] = sha256(p)

    manifest = {
        "schema_version": 1,
        "package_type": "rpent.icl.context",
        "package_id": "piper_medicine_box_to_basket",
        "files": files,
        "memory": [
            {"title": "Task guidance", "path": "memory/task_guidance.md"},
            {"title": "Motion references", "path": "memory/motion_references.md"},
            {"title": "Checks and recovery", "path": "memory/checks_recovery.md"},
        ],
        "skills": [],
        "skill_paths": [],
        "initial_context": [
            {"type": "image", "path": p.relative_to(payload).as_posix(),
             "media_type": "image/jpeg"} for p in frames
        ],
        "metadata": {
            "robot": "PiPER X (can1), eye-in-hand DaBai DC1, fixed third-view camera",
            "task": "put the medicine box into the basket",
            "source": "successful real-robot episodes on 2026-12-04",
            "table_z_mm": -18.0,
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding="utf-8")

    # 自检：用仓库里的加载器验证
    import sys
    sys.path.insert(0, "/home/wjh/SenseNova-RoboRSI")
    from roborsi.agents.context_package import ContextPackage

    pkg = ContextPackage.load(out)
    print("包构建成功:", out)
    print("  package_id:", pkg.package_id)
    print("  manifest_sha256:", pkg.manifest_sha256[:16], "...")
    print("  memory:", [(t, p.name) for t, p in pkg.memory])
    print("  initial_context:", [(e.type, e.path.name) for e in pkg.initial_context])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
