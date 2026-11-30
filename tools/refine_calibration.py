#!/usr/bin/env python3
"""标定结果鲁棒性分析与离群样本剔除实验（lead 侧分析工具，不改动标定模块）。

做的事情：
1. 用全部关键帧求解，统计每样本 B_T_G（棋盘在基座系）偏差，找出离群样本；
2. 迭代剔除偏差最大的样本（保持 >= --min-samples），记录一致性误差变化曲线；
3. 选出 trans_std 最小且样本数足够的子集，重新求解并写出到 --out（默认 results_refined）；
4. 分析每样本偏差与机械臂位姿/关节的相关性，辅助判断系统性误差来源。

用法：
    python3 scripts/refine_calibration.py --session data/sessions/session_x
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calibration.config import load_config  # noqa: E402
from calibration.handeye_solver import _consistency_metrics, solve_handeye  # noqa: E402
from calibration.report import write_outputs  # noqa: E402
from calibration.session import load_session  # noqa: E402


def _bg_deviations(sess, result, method: str) -> np.ndarray:
    """返回每个参与求解样本的 B_T_G 相对均值平移偏差（mm）与旋转偏差（deg）。"""
    m = result.methods[method]
    R_EC = np.asarray(m["R_EC"], dtype=float)
    t_EC = np.asarray(m["t_EC"], dtype=float)
    T_EC = np.eye(4)
    T_EC[:3, :3] = R_EC
    T_EC[:3, 3] = t_EC
    idx = result.meta["used_indices"]
    Ts = [sess.samples[i].T_BE @ T_EC @ p.T_CG for i, p in zip(idx, result.poses)]
    trans = np.array([T[:3, 3] for T in Ts])
    mean_t = trans.mean(axis=0)
    d_t = np.linalg.norm(trans - mean_t, axis=1) * 1000.0
    # 旋转偏差
    from scipy.spatial.transform import Rotation as Rot

    qs = Rot.from_matrix(np.array([T[:3, :3] for T in Ts]))
    d_r = np.array([np.degrees((qs[i].inv() * qs[0]).magnitude()) for i in range(len(qs))])
    return d_t, d_r, idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="results_refined")
    ap.add_argument("--min-samples", type=int, default=25)
    ap.add_argument("--max-drop", type=int, default=12)
    args = ap.parse_args()

    cfg = load_config(args.config)
    sess = load_session(args.session, cfg)
    n_all = len(sess.samples)
    print(f"[refine] 关键帧 {n_all} 个")

    idx = list(range(n_all))
    best = None  # (trans_std, indices, result)
    history = []

    def solve(subset):
        return solve_handeye(sess, cfg, indices=list(subset))

    result = solve(idx)
    d_t, d_r, used = _bg_deviations(sess, result, result.best_method)
    print(f"[refine] 全样本: trans_std={result.methods[result.best_method]['metrics']['trans_std_mm']:.3f}mm "
          f"rot_std={result.methods[result.best_method]['metrics']['rot_std_deg']:.3f}deg "
          f"best={result.best_method}")

    # 相关性分析（系统性误差来源）
    joints = np.array([sess.samples[i].joints_deg for i in used], dtype=float)
    poses = np.array([list(sess.samples[i].t_BE * 1000.0)
                      + list(np.degrees(np.array([
                          np.arctan2(sess.samples[i].R_BE[2, 1], sess.samples[i].R_BE[2, 2]),
                          -np.arcsin(np.clip(sess.samples[i].R_BE[2, 0], -1, 1)),
                          np.arctan2(sess.samples[i].R_BE[1, 0], sess.samples[i].R_BE[0, 0]),
                      ])))
                      for i in used], dtype=float)
    names = ["j1", "j2", "j3", "j4", "j5", "j6",
             "x", "y", "z", "rx", "ry", "rz"]
    feats = np.concatenate([joints, poses], axis=1)
    print("[refine] 偏差与位姿相关性（|Pearson| 最高的 5 项）:")
    corrs = []
    for k, name in enumerate(names):
        c = np.corrcoef(feats[:, k], d_t)[0, 1]
        corrs.append((abs(float(c)), name, float(c)))
    for _, name, c in sorted(corrs, reverse=True)[:5]:
        print(f"    {name:>3}: r={c:+.3f}")

    history.append((len(used), result.methods[result.best_method]["metrics"]["trans_std_mm"], idx[:]))
    best = (result.methods[result.best_method]["metrics"]["trans_std_mm"], list(used), result)

    # 迭代剔除最差样本
    work = list(used)
    worst = list(zip(d_t, work))
    worst.sort(reverse=True)
    dropped = []
    for k in range(min(args.max_drop, len(worst))):
        drop_idx = worst[k][1]
        work = [i for i in work if i != drop_idx]
        if len(work) < args.min_samples:
            break
        dropped.append(drop_idx)
        res = solve(work)
        met = res.methods[res.best_method]["metrics"]
        tstd = met["trans_std_mm"]
        history.append((len(work), tstd, work[:]))
        print(f"[refine] 剔除 {k+1} 个离群样本后: n={len(work)} trans_std={tstd:.3f}mm "
              f"rot_std={met['rot_std_deg']:.3f}deg")
        if tstd < best[0]:
            best = (tstd, work[:], res)

    print(f"[refine] 最优子集: n={len(best[1])} trans_std={best[0]:.3f}mm "
          f"（全样本 {history[0][1]:.3f}mm）")
    out = write_outputs(best[2], cfg, args.out)
    print(f"[refine] 已写出: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
