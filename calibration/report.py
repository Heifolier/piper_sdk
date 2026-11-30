"""结果序列化：results/handeye.yaml、errors.csv、report.json 与控制台摘要。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import CalibrationConfig
from .handeye_solver import SolverOutput


def _jsonable(value: Any) -> Any:
    """把 numpy / Path / tuple 递归转成 JSON/YAML 可序列化的 Python 对象。"""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _method_yaml_dict(item: dict[str, Any]) -> dict[str, Any]:
    """单方法的 YAML 输出块（同时给米与毫米两套 4x4，并注明单位）。"""
    if not item.get("valid"):
        return {"valid": False, "error": item.get("error", "")}
    E = np.asarray(item["E_T_C"], dtype=np.float64)
    E_mm = E.copy()
    E_mm[:3, 3] *= 1000.0
    return {
        "valid": True,
        "E_T_C_m": E.tolist(),
        "E_T_C_mm": E_mm.tolist(),
        "rotation_vector_rad": np.asarray(item["rotation_vector_rad"]).tolist(),
        "rotation_vector_deg": np.degrees(item["rotation_vector_rad"]).tolist(),
        "quaternion_xyzw": np.asarray(item["quaternion_xyzw"]).tolist(),
        "metrics": item["metrics"],
        "consistency_score": item["consistency_score"],
        "passed_thresholds": item["passed"],
    }


def write_outputs(
    result: SolverOutput, cfg: CalibrationConfig, out_dir: str | Path | None = None
) -> dict[str, Path]:
    """写出 results/handeye.yaml、errors.csv、report.json，返回文件路径字典。"""
    if out_dir is None:
        out_dir = Path(str(result.meta.get("session", "."))) / "results"
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    handeye = {
        "meta": _jsonable(result.meta),
        "best_method": result.best_method,
        "best_reason": result.best_reason,
        "methods": {n: _method_yaml_dict(m) for n, m in result.methods.items()},
        "thresholds": _jsonable(result.thresholds),
        "warnings": _jsonable(result.warnings),
        "rejected_samples": _jsonable(result.rejected),
        "repaired_samples": _jsonable(result.repaired),
    }
    if result.holdout is not None:
        handeye["holdout"] = _jsonable(result.holdout)
    yaml_path = out_path / "handeye.yaml"
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(handeye, fh, allow_unicode=True, sort_keys=False, default_flow_style=False)

    # errors.csv：每方法每样本
    csv_path = out_path / "errors.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "method",
                "index",
                "seq",
                "sample_id",
                "trans_dev_mm",
                "rot_dev_deg",
                "reproj_px",
                "pnp_method",
                "order_repaired",
            ]
        )
        for name, item in result.methods.items():
            if not item.get("valid"):
                continue
            errors = item.get("_sample_errors") or []
            for k, pose in enumerate(result.poses):
                dev_t, dev_r = (
                    errors[k] if k < len(errors) else (float("nan"), float("nan"))
                )
                writer.writerow(
                    [
                        name,
                        pose.index,
                        pose.seq,
                        pose.sample_id,
                        f"{dev_t:.6f}",
                        f"{dev_r:.6f}",
                        f"{pose.reproj_px:.6f}",
                        pose.pnp_method,
                        int(pose.order_repaired),
                    ]
                )

    report: dict[str, Any] = {
        "meta": _jsonable(result.meta),
        "best_method": result.best_method,
        "best_reason": result.best_reason,
        "methods": {
            n: {
                "valid": bool(m.get("valid")),
                "error": m.get("error", ""),
                "E_T_C_m": np.asarray(m["E_T_C"]).tolist() if m.get("valid") else None,
                "metrics": m.get("metrics"),
                "consistency_score": m.get("consistency_score"),
                "passed_thresholds": m.get("passed"),
            }
            for n, m in result.methods.items()
        },
        "thresholds": _jsonable(result.thresholds),
        "warnings": _jsonable(result.warnings),
        "rejected_samples": _jsonable(result.rejected),
        "repaired_samples": _jsonable(result.repaired),
    }
    if result.holdout is not None:
        report["holdout"] = _jsonable(result.holdout)
    report_path = out_path / "report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return {"handeye": yaml_path, "errors": csv_path, "report": report_path}


def print_summary(result: SolverOutput) -> None:
    """控制台打印每方法误差表与最优方法。"""
    meta = result.meta
    print(
        f"[calibrate] session={meta['session']} 样本 {meta['n_samples_used']}"
        f"/{meta['n_samples_total']}  RPY={meta['rpy_convention']}"
    )
    header = (
        f"{'method':<12}{'valid':<7}{'trans_std_mm':>13}{'trans_range_mm':>15}"
        f"{'rot_std_deg':>13}{'rot_range_deg':>15}{'reproj_px':>11}{'score':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, m in result.methods.items():
        if not m.get("valid"):
            print(f"{name:<12}{'NO':<7}  {m.get('error', '')}")
            continue
        mt = m["metrics"]
        print(
            f"{name:<12}{'YES':<7}{mt['trans_std_mm']:>13.4f}{mt['trans_range_mm']:>15.4f}"
            f"{mt['rot_std_deg']:>13.4f}{mt['rot_range_deg']:>15.4f}"
            f"{mt['reproj_mean_px']:>11.4f}{m['consistency_score']:>8.3f}"
        )
    print(f"[calibrate] best_method = {result.best_method}")
    print(f"[calibrate] best_reason = {result.best_reason}")
    for warning in result.warnings:
        print(f"[calibrate] 警告: {warning}")
    if result.holdout:
        ho = result.holdout
        hold = ho.get("holdout") or {}
        print(
            f"[calibrate] holdout({ho.get('method')}): n={ho.get('n_holdout', 0)} "
            f"位置误差 {hold.get('trans_err_mm', float('nan')):.3f}mm "
            f"姿态误差 {hold.get('rot_err_deg', float('nan')):.3f}deg "
            f"passed={ho.get('passed')}"
        )
