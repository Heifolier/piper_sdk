#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RGB-D 对齐精度验证（M1 判据）。

棋盘贴在桌面上（高度已知的平面目标），流程：
1. 取一帧 RGB-D（彩色 + 已对齐深度）与当前机械臂末端位姿；
2. 检测棋盘角点（整板可见用 findChessboardCornersSB；被箱子/卫生纸遮挡时用
   「标定会话的基座系棋盘先验 + cornerSubPix + RANSAC」）；
3. 由角点做 solvePnP 得 ``C_T_G``，对每个检测到的角点计算 PnP 的相机系 Z（即沿光轴距离）
   与该像素深度值（5x5 窗口有效值中位数）之差 ``dz``；
4. 打印/落盘统计：目标 |dz| < 10 mm。

用法::

    python3 scripts/rgbd_check.py                       # 打印统计 + 存 debug/rgbd_check/
    python3 scripts/rgbd_check.py --json                # 只输出 JSON（便于程序调用）
    python3 scripts/rgbd_check.py --frames 5            # 多帧重复统计
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2  # noqa: E402

from drivers.depth_camera import DepthCamera  # noqa: E402
from drivers.piper_robot import PiperRobot  # noqa: E402
from vision import chessboard as cb  # noqa: E402
from vision.config import load_config  # noqa: E402
from vision.geometry import load_handeye, project, robot_state_to_base  # noqa: E402
from vision.targets import detect_board  # noqa: E402

_LOG = logging.getLogger("rgbd_check")


def _dist_array(intr: Any) -> np.ndarray:
    return np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3], dtype=np.float64)


def _window_depth(depth_mm: np.ndarray, u: float, v: float, r: int = 2) -> float:
    """(u,v) 周围 (2r+1)^2 窗口的有效深度中位数；无有效值返回 0。"""
    h, w = depth_mm.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    patch = depth_mm[max(0, vi - r):min(h, vi + r + 1), max(0, ui - r):min(w, ui + r + 1)]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else 0.0


def measure(
    bgr: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    T_BE: np.ndarray,
    T_EC: np.ndarray,
    cfg: Any,
) -> dict[str, Any]:
    """单帧对齐误差测量；返回统计字典（含逐角点明细）。"""
    det = detect_board(bgr, depth_mm, K, T_BE, T_EC, cfg=cfg, dist=dist)
    if det is None:
        return {"ok": False, "error": "未检测到棋盘（整板不可见且无先验）"}
    b = cfg.board
    obj = cb.object_points(b.cols, b.rows, b.square_m)
    indices = np.asarray(det.indices, dtype=int)
    corners = np.asarray(det.corners_px, dtype=np.float64)
    R, t = det.T_C_G[:3, :3], det.T_C_G[:3, 3]
    rows = []
    for k, (u, v) in zip(indices, corners):
        P_C = R @ obj[k] + t
        z_pnp = float(P_C[2] * 1000.0)
        z_dep = _window_depth(depth_mm, u, v)
        rows.append({"idx": int(k), "u": round(float(u), 2), "v": round(float(v), 2),
                     "z_pnp_mm": round(z_pnp, 2), "z_depth_mm": round(z_dep, 2),
                     "dz_mm": round(z_pnp - z_dep, 2) if z_dep > 0 else None})
    dz = np.array([r["dz_mm"] for r in rows if r["dz_mm"] is not None], dtype=np.float64)
    # 棋盘中心（内角点网格中心）PnP 3D vs 深度
    center_local = np.array([(b.cols - 1) * b.square_m / 2.0,
                             (b.rows - 1) * b.square_m / 2.0, 0.0])
    center_C = R @ center_local + t
    cu, cv_ = project(center_C, K, dist)
    center_dep = _window_depth(depth_mm, cu, cv_)
    result: dict[str, Any] = {
        "ok": True,
        "board_source": det.source,
        "n_corners": int(len(dz)),
        "reproj_rms_px": round(float(det.reproj_rms_px), 3),
        "confidence": round(float(det.confidence), 3),
        "center_px": [round(cu, 2), round(cv_, 2)],
        "center_z_pnp_mm": round(float(center_C[2] * 1000.0), 2),
        "center_z_depth_mm": round(center_dep, 2),
        "center_dz_mm": round(float(center_C[2] * 1000.0 - center_dep), 2) if center_dep > 0 else None,
        "corners": rows,
    }
    if dz.size:
        absdz = np.abs(dz)
        result.update({
            "dz_mean_mm": round(float(dz.mean()), 3),
            "dz_std_mm": round(float(dz.std()), 3),
            "dz_median_mm": round(float(np.median(dz)), 3),
            "abs_dz_p95_mm": round(float(np.percentile(absdz, 95)), 3),
            "abs_dz_max_mm": round(float(absdz.max()), 3),
            "n_within_10mm": int((absdz <= 10.0).sum()),
            "frac_within_10mm": round(float((absdz <= 10.0).mean()), 4),
            "pass": bool(absdz.size >= 8 and float(np.median(absdz)) <= 10.0
                         and float((absdz <= 10.0).mean()) >= 0.9),
        })
    else:
        result["pass"] = False
        result["error"] = "角点处均无有效深度"
    return result


def _overlay(bgr: np.ndarray, depth_mm: np.ndarray, result: dict[str, Any],
             K: np.ndarray, cfg: Any) -> np.ndarray:
    out = bgr.copy()
    for rec in result.get("corners", []):
        u, v = int(round(rec["u"])), int(round(rec["v"]))
        dz = rec["dz_mm"]
        if dz is None:
            color = (128, 128, 128)
        elif abs(dz) <= 5:
            color = (0, 255, 0)
        elif abs(dz) <= 10:
            color = (0, 165, 255)
        else:
            color = (0, 0, 255)
        cv2.circle(out, (u, v), 4, color, -1)
        if dz is not None:
            cv2.putText(out, f"{dz:+.1f}", (u + 4, v - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.32, color, 1)
    cu, cv_ = result.get("center_px", [None, None])
    if cu is not None and cu == cu:
        cv2.drawMarker(out, (int(round(cu)), int(round(cv_))), (255, 0, 255),
                       cv2.MARKER_CROSS, 14, 2)
    lines = [f"src={result.get('board_source')} n={result.get('n_corners')}",
             f"rms={result.get('reproj_rms_px')}px conf={result.get('confidence')}",
             f"dz med={result.get('dz_median_mm')} mean={result.get('dz_mean_mm')} "
             f"p95|dz|={result.get('abs_dz_p95_mm')} max|dz|={result.get('abs_dz_max_mm')}",
             f"pass={result.get('pass')}"]
    for i, text in enumerate(lines):
        cv2.putText(out, text, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, text, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RGB-D 对齐精度验证（棋盘 PnP vs 深度，目标 <10mm）")
    parser.add_argument("--frames", type=int, default=1, help="成功测量的帧数")
    parser.add_argument("--tries", type=int, default=15,
                        help="最多尝试次数（机械臂被人工拖拽时等它静止且棋盘可见）")
    parser.add_argument("--interval", type=float, default=0.4, help="尝试间隔（秒）")
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    parser.add_argument("--handeye", default=str(_ROOT / "results" / "handeye.yaml"))
    parser.add_argument("--config", default=None, help="configs/vision.yaml 路径")
    parser.add_argument("--save-dir", default=str(_ROOT / "debug" / "rgbd_check"))
    parser.add_argument("--no-save", action="store_true", help="不写调试图")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    out_dir = Path(args.save_dir)
    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)

    cam = DepthCamera(width=args.width, height=args.height, fps=args.fps)
    arm = PiperRobot(can="can0")
    try:
        intr = cam.start()
        K = np.array([[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]])
        dist = _dist_array(intr)
        arm.start()
        time.sleep(0.5)
        results: list[dict[str, Any]] = []
        last_bgr = last_depth = None
        last_good: Optional[dict[str, Any]] = None
        T_EC = load_handeye(args.handeye)
        need = max(1, args.frames)
        for attempt in range(max(1, args.tries)):
            if len([r for r in results if r.get("ok")]) >= need:
                break
            frame = cam.read_frame(timeout=3.0)
            if frame is None:
                time.sleep(args.interval)
                continue
            state = arm.state()
            if state is None:
                time.sleep(args.interval)
                continue
            if not arm.is_steady(window_s=0.2):  # 机械臂正被拖拽：等它停稳
                time.sleep(args.interval)
                continue
            T_BE = robot_state_to_base(state)
            res = measure(frame.bgr, frame.depth_mm, K, dist, T_BE, T_EC, cfg)
            res["host_ns"] = frame.host_ns
            res["aligned"] = bool(frame.aligned)
            res["depth_scale"] = float(frame.depth_scale)
            res["robot_pose"] = {"x_mm": state.x_mm, "y_mm": state.y_mm, "z_mm": state.z_mm,
                                 "rx_deg": state.rx_deg, "ry_deg": state.ry_deg,
                                 "rz_deg": state.rz_deg}
            if res.get("ok"):
                results.append(res)
                last_good = res
                last_bgr, last_depth = frame.bgr, frame.depth_mm
                print(f"帧 {len(results)}: n={res.get('n_corners')} "
                      f"median|dz|={res.get('dz_median_mm')} max|dz|={res.get('abs_dz_max_mm')}",
                      file=sys.stderr)
            else:
                print(f"尝试 {attempt + 1}: {res.get('error')}", file=sys.stderr)
            time.sleep(args.interval)
    finally:
        arm.stop()
        cam.stop()

    good = [r for r in results if r.get("ok")]
    summary: dict[str, Any] = {"ok": bool(good), "frames": results}
    if good:
        med = [r["dz_median_mm"] for r in good]
        summary.update({
            "dz_median_mm": round(float(np.mean(med)), 3),
            "n_corners": int(np.median([r["n_corners"] for r in good])),
            "board_source": good[-1]["board_source"],
            "pass": all(r.get("pass", False) for r in good),
        })
    if not args.no_save and last_bgr is not None and good:
        cv2.imwrite(str(out_dir / "rgbd_align_overlay.jpg"), _overlay(last_bgr, last_depth,
                                                                      good[-1], K, cfg))
        from drivers.depth_camera import _depth_vis
        cv2.imwrite(str(out_dir / "depth_vis.png"), _depth_vis(last_depth))
        with open(out_dir / "result.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        summary["outputs"] = {"overlay": str(out_dir / "rgbd_align_overlay.jpg"),
                              "depth_vis": str(out_dir / "depth_vis.png"),
                              "result_json": str(out_dir / "result.json")}
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        for r in results:
            if not r.get("ok"):
                print(f"检测失败: {r.get('error')}")
                continue
            print(f"棋盘来源={r['board_source']} 可见角点={r['n_corners']} "
                  f"重投影RMS={r['reproj_rms_px']}px 置信度={r['confidence']}")
            print(f"棋盘中心: PnP z={r['center_z_pnp_mm']} mm | 深度 z={r['center_z_depth_mm']} mm "
                  f"| dz={r['center_dz_mm']} mm")
            print(f"角点统计: mean={r['dz_mean_mm']} std={r['dz_std_mm']} "
                  f"median={r['dz_median_mm']} |dz|p95={r['abs_dz_p95_mm']} "
                  f"max|dz|={r['abs_dz_max_mm']} mm | ≤10mm 占比={r['frac_within_10mm']:.1%}")
            print(f"结论: {'PASS' if r.get('pass') else 'FAIL'}（判据: ≥8 点、|dz| 中位数 ≤10mm、≥90% 点 ≤10mm）")
        if "outputs" in summary:
            print("输出:", summary["outputs"])
    return 0 if summary.get("pass", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
