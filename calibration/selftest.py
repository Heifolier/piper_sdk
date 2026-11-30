"""合成数据自检（硬性验收）：``python3 -m calibration.handeye_solver --selftest``。

覆盖：
1. ``chessboard.object_points`` 行优先尺寸/顺序；
2. ``chessboard.detect`` 在透视渲染的合成棋盘图上检测（70 角点、SB、顺序正确）；
3. 合成 session（解析 corners_file 与内联 corners 两种）跑完整求解链，
   5 种 calibrateHandEye 恢复已知 ``E_T_C``（无噪声严格 1e-6 量级）；
4. 加轻微像素噪声的恢复误差表（阈值为与噪声水平相符的合理值）；
5. 留出验证链路与输出文件（handeye.yaml / errors.csv / report.json）。
"""
from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from . import chessboard
from .config import load_config
from .handeye_solver import HAND_EYE_METHODS, solve_handeye
from .report import write_outputs
from .session import load_session
from .synthetic import (
    make_synthetic_dataset,
    random_camera_pose,
    render_board_image,
    write_synthetic_session,
)
from .transforms import rot_angle_deg, rot_angle_rad, split_transform
from .validation import holdout_split, validate_result

# 严格阈值（无噪声）
STRICT_ROT_RAD = 1e-6
STRICT_TRANS_M = 1e-6
# 含噪声阈值（0.3px 角点噪声，与噪声水平相符的合理量级）
# 注：ANDREFF 的平移对像素噪声较敏感（同一噪声下其余方法约 1mm 量级），阈值取 10mm
NOISY_ROT_RAD = 1e-2
NOISY_TRANS_M = 1e-2


def _separator(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def test_object_points() -> bool:
    """物点：70 个、Z=0、行优先（i 行外 j 列内、间距=square）。"""
    objp = chessboard.object_points(0.030, (10, 7))
    ok = True
    checks = {
        "shape_70x3": objp.shape == (70, 3),
        "z_zero": bool(np.allclose(objp[:, 2], 0.0)),
        "origin": bool(np.allclose(objp[0], [0.0, 0.0, 0.0])),
        "col_step": bool(np.isclose(objp[1, 0], 0.030) and np.isclose(objp[1, 1], 0.0)),
        "row_step": bool(np.isclose(objp[10, 0], 0.0) and np.isclose(objp[10, 1], 0.030)),
        "last_point": bool(np.isclose(objp[-1, 0], 9 * 0.030) and np.isclose(objp[-1, 1], 6 * 0.030)),
    }
    for name, passed in checks.items():
        print(f"  object_points {name:<12}: {'OK' if passed else 'FAIL'}")
        ok = ok and passed
    ok_blank, corners_blank, meta_blank = chessboard.detect(np.zeros((120, 160, 3), np.uint8))
    blank_ok = (not ok_blank) and corners_blank is None and meta_blank["method"] == ""
    print(f"  detect 空白图应失败   : {'OK' if blank_ok else 'FAIL'}")
    return bool(ok and blank_ok)


def test_chessboard_detect() -> tuple[bool, dict[str, Any]]:
    """在透视渲染的合成棋盘图上检测，并验证角点顺序与物点行优先一致。"""
    cfg = load_config()
    rng = np.random.default_rng(2024)
    cols, rows = cfg.board.cols, cfg.board.rows
    square = float(cfg.board.square_m)
    image_size = (640, 480)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    T_CG = random_camera_pose(rng, K, cols, rows, square, image_size)
    img = render_board_image(T_CG, K, image_size, {"cols": cols, "rows": rows, "square_m": square})
    ok, corners, meta = chessboard.detect(img, (cols, rows))
    info: dict[str, Any] = {"ok": bool(ok), "meta": {k: meta[k] for k in ("method", "n", "all_points", "elapsed_ms")}}

    objp = chessboard.object_points(square, (cols, rows))
    expected = _project_points(objp, T_CG, K)
    checks: dict[str, bool] = {
        "detected": bool(ok and corners is not None and corners.shape == (cols * rows, 1, 2)),
        "all_70": bool(meta.get("all_points")),
        "used_SB": str(meta.get("method", "")).startswith("SB"),
        "row_major_order": False,
        "pnp_recovers_board": False,
        "order_sensitive": False,
    }
    if ok and corners is not None:
        c = corners.reshape(-1, 2)
        dists = np.linalg.norm(c - expected, axis=1)
        info["order_mean_px"] = float(dists.mean())
        info["order_max_px"] = float(dists.max())
        checks["row_major_order"] = bool(dists.mean() < 2.0 and dists.max() < 8.0)

        obj_pts = objp.reshape(-1, 1, 3).astype(np.float64)
        img_pts = c.reshape(-1, 1, 2).astype(np.float32)
        ok_pnp, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, K, np.zeros(5), flags=cv2.SOLVEPNP_IPPE
        )
        if ok_pnp:
            R_est = cv2.Rodrigues(rvec)[0]
            t_est = np.asarray(tvec).reshape(3)
            R_gt, t_gt = split_transform(T_CG)
            rot_err = rot_angle_deg(R_est, R_gt)
            t_err_mm = float(np.linalg.norm(t_est - t_gt) * 1000.0)
            info["pnp_rot_err_deg"] = rot_err
            info["pnp_trans_err_mm"] = t_err_mm
            checks["pnp_recovers_board"] = bool(rot_err < 1.0 and t_err_mm < 5.0)
            # 反序角点应得到 180° 级别的错误，证明顺序有意义
            ok_rev, rvec_rev, _ = cv2.solvePnP(
                obj_pts, img_pts[::-1], K, np.zeros(5), flags=cv2.SOLVEPNP_IPPE
            )
            if ok_rev:
                rot_err_rev = rot_angle_deg(cv2.Rodrigues(rvec_rev)[0], R_gt)
                info["reversed_order_rot_err_deg"] = rot_err_rev
                checks["order_sensitive"] = bool(rot_err_rev > 90.0)
    for name, passed in checks.items():
        print(f"  detect {name:<20}: {'OK' if passed else 'FAIL'}")
    if "order_mean_px" in info:
        print(
            f"  detect 角点-期望投影误差 : mean={info['order_mean_px']:.3f}px "
            f"max={info['order_max_px']:.3f}px  方法={info['meta']['method']}"
        )
    if "pnp_rot_err_deg" in info:
        print(
            f"  solvePnP(C_T_G) 误差    : rot={info['pnp_rot_err_deg']:.4f}deg "
            f"trans={info['pnp_trans_err_mm']:.4f}mm "
            f"（反序 rot={info.get('reversed_order_rot_err_deg', float('nan')):.1f}deg）"
        )
    return bool(all(checks.values())), info


def _project_points(objp: np.ndarray, T_CG: np.ndarray, K: np.ndarray) -> np.ndarray:
    R, t = split_transform(T_CG)
    proj, _ = cv2.projectPoints(objp.reshape(-1, 1, 3), cv2.Rodrigues(R)[0], t, K, np.zeros(5))
    return proj.reshape(-1, 2)


def _check_outputs(out_dir: Path, n_samples: int, methods: int) -> tuple[bool, dict[str, Any]]:
    """检查 handeye.yaml / errors.csv / report.json 的结构与内容。"""
    info: dict[str, Any] = {}
    ok = True
    with open(out_dir / "handeye.yaml", "r", encoding="utf-8") as fh:
        yaml_data = yaml.safe_load(fh)
    ok = ok and isinstance(yaml_data, dict) and "methods" in yaml_data and "best_method" in yaml_data
    best = yaml_data.get("best_method")
    block = (yaml_data.get("methods") or {}).get(best) or {}
    ok = ok and block.get("valid") is True
    E_m = np.asarray(block.get("E_T_C_m"), dtype=np.float64)
    E_mm = np.asarray(block.get("E_T_C_mm"), dtype=np.float64)
    ok = ok and E_m.shape == (4, 4) and E_mm.shape == (4, 4)
    ok = ok and bool(np.allclose(E_mm[:3, 3], E_m[:3, 3] * 1000.0))
    ok = ok and len(block.get("rotation_vector_rad") or []) == 3
    ok = ok and len(block.get("quaternion_xyzw") or []) == 4
    info["yaml_best"] = best
    info["yaml_E_T_C_m"] = E_m.tolist()

    with open(out_dir / "report.json", "r", encoding="utf-8") as fh:
        report = json.load(fh)
    ok = ok and report.get("best_method") == best and "methods" in report
    with open(out_dir / "errors.csv", "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ok = ok and len(rows) == n_samples * methods
    info["csv_rows"] = len(rows)
    ok = ok and all("trans_dev_mm" in r and "reproj_px" in r for r in rows)
    return bool(ok), info


def test_handeye_recovery(
    noise_px: float, seed: int, strict: bool
) -> tuple[bool, dict[str, Any]]:
    """合成 session -> 完整求解链，检查 5 种方法恢复 E_T_C 的误差。"""
    cfg = load_config()
    dataset = make_synthetic_dataset(n_samples=18, noise_px=noise_px, seed=seed, config=cfg)
    R_gt, t_gt = split_transform(dataset.E_T_C)
    rot_thr = STRICT_ROT_RAD if strict else NOISY_ROT_RAD
    trans_thr = STRICT_TRANS_M if strict else NOISY_TRANS_M

    info: dict[str, Any] = {"per_method": {}, "checks": {}}
    with tempfile.TemporaryDirectory(prefix="handeye_selftest_") as tmp:
        session_dir = Path(tmp) / "session_synthetic"
        write_synthetic_session(session_dir, dataset, cfg)
        session = load_session(session_dir, cfg)
        info["n_loaded"] = len(session.samples)
        result = solve_handeye(session, cfg)
        out_dir = Path(tmp) / "results"
        paths = write_outputs(result, cfg, out_dir=out_dir)
        info["paths"] = {k: str(v) for k, v in paths.items()}

        outputs_ok, out_info = _check_outputs(out_dir, len(session.samples), len(HAND_EYE_METHODS))
        info["outputs"] = out_info

        all_ok = True
        for name in cfg.solver.handeye_methods:
            item = result.methods.get(name) or {}
            if not item.get("valid"):
                info["per_method"][name] = {"valid": False, "error": item.get("error", "")}
                all_ok = False
                continue
            R_EC, t_EC = split_transform(item["E_T_C"])
            rot_err = rot_angle_rad(R_EC, R_gt)
            trans_err = float(np.linalg.norm(t_EC - t_gt))
            passed = bool(rot_err <= rot_thr and trans_err <= trans_thr)
            info["per_method"][name] = {
                "valid": True,
                "rot_err_rad": rot_err,
                "trans_err_m": trans_err,
                "passed": passed,
            }
            all_ok = all_ok and passed
        info["checks"]["outputs"] = outputs_ok
        all_ok = all_ok and outputs_ok

        # 留出验证链路（默认每 5 取 1）：只检查能跑通且数值有限
        try:
            train_idx, hold_idx = holdout_split(session, cfg)
            result_train = solve_handeye(session, cfg, indices=train_idx)
            hold = validate_result(result_train, session, cfg, holdout_indices=hold_idx)
            finite = bool(
                np.isfinite(hold["holdout"]["trans_err_mm"])
                and np.isfinite(hold["holdout"]["rot_err_deg"])
            )
            info["holdout"] = {
                "n_train": hold["n_train"],
                "n_holdout": hold["n_holdout"],
                "trans_err_mm": hold["holdout"]["trans_err_mm"],
                "rot_err_deg": hold["holdout"]["rot_err_deg"],
                "finite": finite,
            }
            info["checks"]["holdout"] = finite
            all_ok = all_ok and finite
        except Exception as exc:  # 留出链路失败视为自检失败（附原因）
            info["holdout"] = {"error": str(exc)}
            info["checks"]["holdout"] = False
            all_ok = False
    info["thresholds"] = {"rot_rad": rot_thr, "trans_m": trans_thr}
    info["all_ok"] = bool(all_ok)
    return bool(all_ok), info


def _print_error_table(info: dict[str, Any]) -> None:
    print(
        f"  {'method':<12}{'rot_err_rad':>14}{'trans_err_m':>14}{'trans_err_mm':>14}{'pass':>8}"
    )
    print("  " + "-" * 60)
    thr = info.get("thresholds") or {}
    print(
        f"  阈值: rot_err_rad<={thr.get('rot_rad', float('nan')):.1e}  "
        f"trans_err_m<={thr.get('trans_m', float('nan')):.1e}"
    )
    for name, item in info["per_method"].items():
        if not item.get("valid"):
            print(f"  {name:<12}{'INVALID':>14}  {item.get('error', '')}")
            continue
        print(
            f"  {name:<12}{item['rot_err_rad']:>14.3e}{item['trans_err_m']:>14.3e}"
            f"{item['trans_err_m'] * 1000.0:>14.4f}{('YES' if item['passed'] else 'NO'):>8}"
        )
    if "holdout" in info and "trans_err_mm" in info["holdout"]:
        h = info["holdout"]
        print(
            f"  留出验证: 训练 {h['n_train']} / 验证 {h['n_holdout']}  "
            f"验证集位置误差 {h['trans_err_mm']:.3f}mm 姿态误差 {h['rot_err_deg']:.4f}deg"
        )
    if "outputs" in info:
        print(f"  输出检查: csv_rows={info['outputs'].get('csv_rows')} best={info['outputs'].get('yaml_best')}")


def run_selftest() -> int:
    """执行全部自检，返回进程退出码（0=PASS）。"""
    print("PiPER 手眼标定 —— 合成数据自检（无需硬件）")
    results: dict[str, bool] = {}

    _separator("1) object_points / detect 基础行为")
    results["object_points"] = test_object_points()

    _separator("2) chessboard.detect 合成棋盘图检测与物点顺序一致性")
    ok_detect, _ = test_chessboard_detect()
    results["chessboard_detect"] = ok_detect

    _separator("3) 5 种手眼算法恢复已知 E_T_C（无噪声，严格阈值 1e-6）")
    ok_strict, info_strict = test_handeye_recovery(noise_px=0.0, seed=11, strict=True)
    _print_error_table(info_strict)
    results["handeye_strict"] = ok_strict

    _separator("4) 含轻微角点噪声（0.3px）的恢复误差（合理阈值）")
    ok_noisy, info_noisy = test_handeye_recovery(noise_px=0.3, seed=12, strict=False)
    _print_error_table(info_noisy)
    results["handeye_noisy"] = ok_noisy

    _separator("自检结论")
    all_ok = True
    for name, passed in results.items():
        print(f"  {name:<20}: {'PASS' if passed else 'FAIL'}")
        all_ok = all_ok and passed
    print(f"\n结果: {'PASS ✅' if all_ok else 'FAIL ❌'}")
    return 0 if all_ok else 1
