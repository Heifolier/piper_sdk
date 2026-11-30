#!/usr/bin/env python3
"""手眼标定留出验证 CLI：用 results/handeye.yaml 的 E_T_C 在 session 上做训练/验证集对比。

用法示例：
    python3 scripts/validate.py --session data/sessions/session_x
    python3 scripts/validate.py --session <dir> --matrix results/handeye.yaml --method PARK
    python3 scripts/validate.py --session <dir> --holdout 3          # 每隔 3 个取 1
    python3 scripts/validate.py --session <dir> --holdout 0,7,11     # 显式样本 id/seq
退出码：0 评估完成（--strict 时要求阈值通过）；1 阈值未通过；2 参数/数据错误。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.cli import parse_holdout_arg  # noqa: E402
from calibration.config import load_config  # noqa: E402
from calibration.session import SessionError, load_session  # noqa: E402
from calibration.validation import (  # noqa: E402
    ValidationError,
    holdout_split,
    load_matrix_yaml,
    validate_matrix,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/validate.py",
        description="用手眼标定结果 E_T_C 做留出验证：训练/验证集 B_T_G 一致性对比",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--session", type=str, required=True, help="session 目录")
    parser.add_argument(
        "--matrix", type=str, default="results/handeye.yaml", help="标定结果 YAML（含 E_T_C）"
    )
    parser.add_argument("--method", type=str, default=None, help="指定方法名（默认取 best_method）")
    parser.add_argument("--config", type=str, default=None, help="配置文件（默认 configs/calibration.yaml）")
    parser.add_argument(
        "--holdout", type=str, default=None, help="留出策略：整数=每隔 k 个取 1；或逗号分隔 id/seq"
    )
    parser.add_argument("--out", type=str, default=None, help="验证结果 JSON 输出路径")
    parser.add_argument("--strict", action="store_true", help="阈值未通过时返回非 0 退出码")
    parser.add_argument("--quiet", action="store_true", help="不打印过程信息")
    return parser


def _print_table(val: dict) -> None:
    print(f"[validate] method={val['method']}  train={val['n_train']}  holdout={val['n_holdout']}")
    header = f"  {'split':<9}{'trans_err_mm':>14}{'rot_err_deg':>13}{'trans_std_mm':>14}{'rot_std_deg':>13}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    tr, ho = val["train"], val["holdout"]
    print(
        f"  {'train':<9}{tr['trans_err_mm']:>14.4f}{tr['rot_err_deg']:>13.4f}"
        f"{tr['trans_std_mm']:>14.4f}{tr['rot_std_deg']:>13.4f}"
    )
    print(
        f"  {'holdout':<9}{ho['trans_err_mm']:>14.4f}{ho['rot_err_deg']:>13.4f}"
        f"{ho['dispersion']['trans_std_mm']:>14.4f}{ho['dispersion']['rot_std_deg']:>13.4f}"
    )
    thr = val["thresholds"]
    print(
        f"  阈值: trans_err_mm<={thr['holdout_trans_err_mm']} rot_err_deg<={thr['holdout_rot_err_deg']}"
        f"  -> {'PASS' if val['passed'] else 'FAIL'}"
    )
    if val.get("skipped"):
        print(f"  跳过样本: {val['skipped']}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        stride, ids = parse_holdout_arg(args.holdout)
        if stride:
            cfg.validation.holdout_stride = stride
        if ids:
            cfg.validation.holdout_ids = ids
        session = load_session(args.session, cfg)
        E, method, meta = load_matrix_yaml(args.matrix, args.method)
        if not args.quiet:
            print(
                f"[validate] session={session.path} matrix={args.matrix} "
                f"method={method} 样本={len(session.samples)}"
            )
        _, hold_idx = holdout_split(session, cfg)
        val = validate_matrix(session, cfg, E, method=method, holdout_indices=hold_idx)
        val["matrix_path"] = str(args.matrix)
        val["matrix_meta_session"] = (meta or {}).get("session")
        _print_table(val)
        out_path = Path(args.out) if args.out else Path(args.matrix).parent / "validation.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(val, fh, ensure_ascii=False, indent=2)
        print(f"[validate] 验证结果已写出: {out_path}")
        if args.strict and not val["passed"]:
            return 1
        return 0
    except (SessionError, ValidationError) as exc:
        print(f"[validate] 失败: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
