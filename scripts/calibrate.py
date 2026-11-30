#!/usr/bin/env python3
"""PiPER 手眼标定求解 CLI（薄封装，参数见 --help）。

用法示例：
    python3 scripts/calibrate.py --session data/sessions/session_20261126_180000
    python3 scripts/calibrate.py --session <dir> --validate --holdout 5
    python3 scripts/calibrate.py --session <dir> --out results --methods PARK,TSAI
    python3 scripts/calibrate.py --selftest      # 合成数据自检（无需硬件）
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.cli import run_cli  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    return run_cli(argv, prog="scripts/calibrate.py")


if __name__ == "__main__":
    sys.exit(main())
