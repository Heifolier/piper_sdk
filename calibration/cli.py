"""命令行入口（scripts/calibrate.py 与 ``python3 -m calibration.handeye_solver`` 共用）。"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Sequence

from .config import load_config
from .handeye_solver import SolverError, SolverOutput, solve_handeye
from .report import print_summary, write_outputs
from .session import SessionError, load_session


def parse_holdout_arg(value: str | None) -> tuple[int, list[str]]:
    """--holdout 参数：整数=stride（每隔 k 个取 1）；否则视为逗号分隔的样本 id/seq。"""
    if value is None or str(value).strip() == "":
        return 0, []
    text = str(value).strip()
    try:
        return int(text), []
    except ValueError:
        return 0, [part.strip() for part in text.split(",") if part.strip()]


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "PiPER 手眼标定求解（eye-in-hand）：solvePnP + 5 种 calibrateHandEye + "
            "一致性/留出验证。示例: python3 scripts/calibrate.py --session data/sessions/session_x --validate"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--selftest", action="store_true", help="运行合成数据自检（无需硬件）")
    parser.add_argument(
        "--session", type=str, default=None, help="session 目录（含 keyframes/samples.json）"
    )
    parser.add_argument(
        "--config", type=str, default=None, help="配置文件（默认 configs/calibration.yaml）"
    )
    parser.add_argument("--out", type=str, default=None, help="结果输出目录（默认 <session>/results）")
    parser.add_argument(
        "--methods", type=str, default=None, help="逗号分隔的手眼方法子集，如 PARK,TSAI"
    )
    parser.add_argument("--no-repair", action="store_true", help="关闭角点顺序自动修复")
    parser.add_argument("--validate", action="store_true", help="用训练/留出集验证（默认每 5 取 1）")
    parser.add_argument(
        "--holdout",
        type=str,
        default=None,
        help="留出策略：整数=每隔 k 个取 1；或逗号分隔样本 id/seq",
    )
    parser.add_argument("--quiet", action="store_true", help="不打印额外过程信息")
    return parser


def run_cli(argv: Sequence[str] | None = None, prog: str | None = None) -> int:
    """执行 CLI，返回进程退出码（0 成功，1 求解失败，2 参数错误）。"""
    args = build_parser(prog).parse_args(argv)
    if args.selftest:
        from .selftest import run_selftest

        return run_selftest()
    if not args.session:
        print("[calibrate] 错误: 需要 --session <dir>（或使用 --selftest）", file=sys.stderr)
        return 2
    t0 = time.time()
    try:
        cfg = load_config(args.config)
        if args.methods:
            cfg.solver.handeye_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        if args.no_repair:
            cfg.solver.auto_repair_order = False
        stride, holdout_ids = parse_holdout_arg(args.holdout)
        if stride:
            cfg.validation.holdout_stride = stride
        if holdout_ids:
            cfg.validation.holdout_ids = holdout_ids
        session = load_session(args.session, cfg)
        if not args.quiet:
            print(f"[calibrate] 读取 session: {session.path}（{len(session.samples)} 个有效样本）")

        result: SolverOutput
        if args.validate:
            from .validation import holdout_split, validate_result

            train_idx, hold_idx = holdout_split(session, cfg)
            if not args.quiet:
                print(f"[calibrate] 训练 {len(train_idx)} / 留出 {len(hold_idx)} 样本")
            result = solve_handeye(session, cfg, indices=train_idx)
            result.holdout = validate_result(result, session, cfg, holdout_indices=hold_idx)
        else:
            result = solve_handeye(session, cfg)
        paths = write_outputs(result, cfg, out_dir=args.out)
        print_summary(result)
        print(f"[calibrate] 结果已写出: {paths['handeye']}")
        print(f"[calibrate]               {paths['errors']}")
        print(f"[calibrate]               {paths['report']}")
        print(f"[calibrate] 耗时 {time.time() - t0:.2f}s")
        return 0
    except (SolverError, SessionError) as exc:
        print(f"[calibrate] 求解失败: {exc}", file=sys.stderr)
        return 1
