#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PiPER 只读探针（临时脚本，验证完可删）：采 200 帧，给出现场数值证据。

回答 5 个问题（全部只读，不下发任何运动/使能指令）：
1) 末端位姿 XYZ 反馈的真实单位（是否 0.001 mm，量级是否与 600mm 臂展相符）；
2) RPY 缩放（是否 0.001°）与欧拉角顺序：用 **PiPER X URDF 正解**逐帧交叉校验，
   并对比 ZYX / XYZ 两种解释；
3) 反馈 RPY 组成的旋转矩阵是否正交（RᵀR=I、det=+1）；
4) 静态噪声（关节角/位姿抖动 σ 与峰峰值），用于设定 is_steady 阈值；
5) 反馈时间戳语义（设备时间 vs 主机接收时间）与 Hz 字段。

用法：python3 -m drivers._robot_probe [--frames 200 --poll-hz 200]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np

from piper_sdk import C_PiperInterface_V2

from drivers._piper_x_kin import piper_x_fk, rpy_to_matrix

_JOINT_FIELDS = [f"joint_{i}" for i in range(1, 7)]


def rpy_xyz_to_matrix(r: list[float], p: list[float], y: list[float]) -> np.ndarray:
    """另一种假设：R = Rx(r)·Ry(p)·Rz(y)（XYZ 内旋）。"""
    rd, pd, yd = np.deg2rad([r, p, y])
    cr, sr = np.cos(rd), np.sin(rd)
    cp, sp = np.cos(pd), np.sin(pd)
    cy, sy = np.cos(yd), np.sin(yd)
    R = np.empty(np.shape(r) + (3, 3), dtype=float)
    R[..., 0, 0] = cy * cp
    R[..., 0, 1] = -sy * cp
    R[..., 0, 2] = sp
    R[..., 1, 0] = cy * sp * sr + sy * cr
    R[..., 1, 1] = -sy * sp * sr + cy * cr
    R[..., 1, 2] = -cp * sr
    R[..., 2, 0] = -cy * sp * cr + sy * sr
    R[..., 2, 1] = sy * sp * cr + cy * sr
    R[..., 2, 2] = cp * cr
    return R


def geodesic_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """批量测地角（度）。"""
    Rrel = np.einsum("nji,njk->nik", Ra, Rb)
    cosv = (np.trace(Rrel, axis1=1, axis2=2) - 1.0) / 2.0
    return np.rad2deg(np.arccos(np.clip(cosv, -1.0, 1.0)))


def collect(piper: C_PiperInterface_V2, frames: int, poll_hz: float) -> list[dict[str, Any]]:
    """按 poll_hz 轮询采集；只调用 Get* 读取接口。"""
    rows: list[dict[str, Any]] = []
    period, t_next = 1.0 / poll_hz, time.perf_counter()
    for seq in range(frames):
        t_next += period
        dt = t_next - time.perf_counter()
        time.sleep(dt) if dt > 0 else None
        if dt <= 0:
            t_next = time.perf_counter()
        host_ns, wall = time.monotonic_ns(), time.time()
        j, e, s, g = (piper.GetArmJointMsgs(), piper.GetArmEndPoseMsgs(),
                      piper.GetArmStatus(), piper.GetArmGripperMsgs())
        js, ep, st = j.joint_state, e.end_pose, s.arm_status
        rows.append({
            "seq": seq, "host_ns": host_ns, "wall": wall,
            "joints_mdeg": [getattr(js, f) for f in _JOINT_FIELDS],
            "joint_ts": j.time_stamp, "joint_hz": j.Hz,
            "pose_raw": [ep.X_axis, ep.Y_axis, ep.Z_axis, ep.RX_axis, ep.RY_axis, ep.RZ_axis],
            "pose_ts": e.time_stamp, "pose_hz": e.Hz,
            "status_ts": s.time_stamp, "status_hz": s.Hz,
            "gripper_ts": g.time_stamp, "gripper_hz": g.Hz,
            "ctrl_mode": int(st.ctrl_mode), "arm_status": int(st.arm_status),
            "motion_status": int(st.motion_status), "teach_status": int(st.teach_status),
            "gripper_mm": float(g.gripper_state.grippers_angle) * 1e-3,
        })
    return rows


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    joints = np.asarray([r["joints_mdeg"] for r in rows], float) / 1000.0
    raw = np.asarray([r["pose_raw"] for r in rows], float)
    pos_mm, rpy_deg = raw[:, :3] * 1e-3, raw[:, 3:] * 1e-3
    host_ns = np.asarray([r["host_ns"] for r in rows], np.int64)
    wall = np.asarray([r["wall"] for r in rows], float)
    joint_ts = np.asarray([r["joint_ts"] for r in rows], float)
    pose_ts = np.asarray([r["pose_ts"] for r in rows], float)

    out: dict[str, Any] = {"n": n, "status": {k: rows[-1][k] for k in
                          ("ctrl_mode", "arm_status", "motion_status", "teach_status")},
                           "gripper_mm": rows[-1]["gripper_mm"],
                           "hz_fields": {k: round(rows[-1][k], 2) for k in
                                         ("joint_hz", "pose_hz", "status_hz", "gripper_hz")}}
    dist = np.linalg.norm(pos_mm, axis=1)
    out["pose"] = {"xyz_mean_mm": pos_mm.mean(0).tolist(),
                   "xyz_min_mm": pos_mm.min(0).tolist(), "xyz_max_mm": pos_mm.max(0).tolist(),
                   "reach_mean_mm": float(dist.mean()),
                   "rpy_mean_deg": rpy_deg.mean(0).tolist()}

    # 1) 单位假设：拿 piper_x 正解做参照
    fk = np.asarray([piper_x_fk(j) for j in joints], float)
    units = {}
    for name, scale in (("0.001mm", 1e-3), ("0.01mm", 1e-2), ("0.1mm", 1e-1)):
        err = (raw[:, :3] * scale - fk[:, :3])
        units[name] = {"rms_mm": float(np.sqrt(np.mean(err ** 2))),
                       "mean_abs_mm": np.mean(np.abs(err), 0).tolist()}
    out["unit_hypotheses_vs_piper_x_fk"] = units

    # 2) RPY 顺序：ZYX 与 XYZ 两种解释分别对 piper_x 正解
    R_fk = np.asarray([rpy_to_matrix(*f) for f in fk[:, 3:]])
    R_fb_zyx = np.asarray([rpy_to_matrix(*p) for p in rpy_deg])
    R_fb_xyz = rpy_xyz_to_matrix(rpy_deg[:, 0], rpy_deg[:, 1], rpy_deg[:, 2])
    out["rpy"] = {
        "component_diff_mean_deg": np.mean(np.abs(fk[:, 3:] - rpy_deg), 0).tolist(),
        "geodesic_zyx_deg_mean": float(np.mean(geodesic_deg(R_fb_zyx, R_fk))),
        "geodesic_xyz_deg_mean": float(np.mean(geodesic_deg(R_fb_xyz, R_fk))),
    }
    out["fk_xyz_err_mm"] = {"mean": (fk[:, :3] - pos_mm).mean(0).tolist(),
                            "rms": float(np.sqrt(np.mean((fk[:, :3] - pos_mm) ** 2)))}

    # 3) 正交性
    ortho = {}
    for name, R in (("feedback_zyx", R_fb_zyx), ("feedback_xyz", R_fb_xyz)):
        ortho[name] = {"max_abs_RtR_minus_I": float(np.max(np.abs(
            np.einsum("nji,njk->nik", R, R) - np.eye(3)))),
            "max_abs_det_minus_1": float(np.max(np.abs(np.linalg.det(R) - 1.0)))}
    out["orthonormality"] = ortho

    # 4) 静态噪声
    out["noise"] = {
        "joints_std_deg": joints.std(0, ddof=1).tolist(),
        "joints_p2p_deg": (joints.max(0) - joints.min(0)).tolist(),
        "pose_xyz_std_mm": pos_mm.std(0, ddof=1).tolist(),
        "pose_xyz_p2p_mm": (pos_mm.max(0) - pos_mm.min(0)).tolist(),
        "pose_rpy_std_deg": rpy_deg.std(0, ddof=1).tolist(),
        "pose_rpy_p2p_deg": (rpy_deg.max(0) - rpy_deg.min(0)).tolist(),
        "unique": {"joints": [int(len(np.unique(joints[:, i]))) for i in range(6)],
                   "pose_xyz": [int(len(np.unique(pos_mm[:, i]))) for i in range(3)],
                   "pose_rpy": [int(len(np.unique(rpy_deg[:, i]))) for i in range(3)]},
    }

    # 5) 时间戳
    out["timing"] = {
        "actual_sample_hz": float((n - 1) / ((host_ns[-1] - host_ns[0]) * 1e-9)),
        "joint_ts_epoch": bool(1.5e9 < joint_ts[0] < 2.0e9),
        "pose_ts_epoch": bool(1.5e9 < pose_ts[0] < 2.0e9),
        "joint_ts_span_s": float(joint_ts[-1] - joint_ts[0]),
        "wall_minus_joint_ts_ms_mean": float(np.mean(wall - joint_ts) * 1e3),
        "wall_minus_joint_ts_ms_p95": float(np.percentile(wall - joint_ts, 95) * 1e3),
        "wall_minus_pose_ts_ms_mean": float(np.mean(wall - pose_ts) * 1e3),
        "joint_ts_unique_ratio": float(len(np.unique(joint_ts)) / n),
        "pose_ts_unique_ratio": float(len(np.unique(pose_ts)) / n),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="PiPER 只读探针（绝不发送任何 CAN 帧）")
    ap.add_argument("--can", default="can0")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--poll-hz", type=float, default=200.0)
    ap.add_argument("--json-out", default="/tmp/robot_probe.json")
    args = ap.parse_args()

    print(f"[probe] 只读连接 {args.can}（ConnectPort(piper_init=False)，零 TX）...")
    piper = C_PiperInterface_V2(args.can)
    piper.ConnectPort(piper_init=False)
    time.sleep(0.3)
    try:
        rows = collect(piper, args.frames, args.poll_hz)
    finally:
        piper.DisconnectPort()
    res = analyze(rows)
    _print_report(res)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump({"result": res, "samples": rows}, f, ensure_ascii=False, indent=1)
    print(f"[probe] 明细已写入 {args.json_out}")
    return 0


def _print_report(res: dict[str, Any]) -> None:
    print("=" * 84)
    print(f"PiPER 只读探针：{res['n']} 帧  CAN=can0（左臂，PiPER X）")
    print("=" * 84)
    print("状态:", json.dumps(res["status"], ensure_ascii=False),
          "夹爪(mm):", res["gripper_mm"], "Hz 字段:", res["hz_fields"])
    p, t, ns = res["pose"], res["timing"], res["noise"]
    print("\n[1] 位姿量级（按 0.001mm / 0.001° 缩放）")
    print("   xyz 均值(mm):", [round(v, 3) for v in p["xyz_mean_mm"]],
          " 到基座 %.1f mm（臂展约 600mm）" % p["reach_mean_mm"])
    print("   RPY 均值(deg):", [round(v, 4) for v in p["rpy_mean_deg"]])
    print("   单位假设误差 RMS vs piper_x 正解:",
          {k: round(v["rms_mm"], 2) for k, v in res["unit_hypotheses_vs_piper_x_fk"].items()})
    print("\n[2] RPY 顺序（piper_x URDF 正解 vs 反馈）")
    print("   rpy 分量差均值(deg):", [round(v, 5) for v in res["rpy"]["component_diff_mean_deg"]])
    print("   测地角: ZYX解释 %.5f deg   XYZ解释 %.5f deg" % (
        res["rpy"]["geodesic_zyx_deg_mean"], res["rpy"]["geodesic_xyz_deg_mean"]))
    print("   xyz 误差: 均值 %s mm, RMS %.4f mm" % (
        [round(v, 4) for v in res["fk_xyz_err_mm"]["mean"]], res["fk_xyz_err_mm"]["rms"]))
    print("\n[3] 反馈 RPY 旋转矩阵正交性")
    for k, v in res["orthonormality"].items():
        print(f"   {k}: max|RᵀR-I|={v['max_abs_RtR_minus_I']:.2e}, "
              f"max|det-1|={v['max_abs_det_minus_1']:.2e}")
    print("\n[4] 静态噪声（σ / 峰峰值 / 唯一值）")
    for i in range(6):
        print(f"   j{i + 1}: σ={ns['joints_std_deg'][i]:.5f}° p2p={ns['joints_p2p_deg'][i]:.5f}° "
              f"唯一值={ns['unique']['joints'][i]}")
    for i, ax in enumerate("xyz"):
        print(f"   {ax}: σ={ns['pose_xyz_std_mm'][i]:.4f}mm p2p={ns['pose_xyz_p2p_mm'][i]:.4f}mm "
              f"唯一值={ns['unique']['pose_xyz'][i]}")
    for i, ax in enumerate(("rx", "ry", "rz")):
        print(f"   {ax}: σ={ns['pose_rpy_std_deg'][i]:.5f}° p2p={ns['pose_rpy_p2p_deg'][i]:.5f}° "
              f"唯一值={ns['unique']['pose_rpy'][i]}")
    print("\n[5] 时间戳 / 采样")
    print("   实际采样频率: %.2f Hz" % t["actual_sample_hz"])
    print("   joint_ts/pose_ts 为 epoch 秒（主机接收时间，非设备时间）:",
          t["joint_ts_epoch"], t["pose_ts_epoch"])
    print("   wall - joint_ts: 均值 %.3f ms, p95 %.3f ms；去重率 %.3f/%.3f" % (
        t["wall_minus_joint_ts_ms_mean"], t["wall_minus_joint_ts_ms_p95"],
        t["joint_ts_unique_ratio"], t["pose_ts_unique_ratio"]))
    print("=" * 84)


if __name__ == "__main__":
    raise SystemExit(main())
