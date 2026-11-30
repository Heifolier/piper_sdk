"""PiPER 手眼标定求解包（calib-dev 作用域）。

对外主要接口（按需惰性导入，避免 ``python3 -m calibration.handeye_solver`` 的重复导入告警）：
- :func:`calibration.chessboard.detect` / :func:`calibration.chessboard.object_points`
- :func:`calibration.session.load_session`
- :func:`calibration.handeye_solver.solve_handeye`
- :func:`calibration.validation.holdout_split` / ``validate_result`` / ``validate_matrix``
- CLI：``python3 scripts/calibrate.py --session <dir>``、``python3 scripts/validate.py ...``
- 自检：``python3 -m calibration.handeye_solver --selftest``
"""
from __future__ import annotations

from typing import Any

_LAZY_ATTRS: dict[str, str] = {
    "CHECKERBOARD": "chessboard",
    "SQUARE_SIZE": "chessboard",
    "detect": "chessboard",
    "object_points": "chessboard",
    "CalibrationConfig": "config",
    "load_config": "config",
    "HAND_EYE_METHODS": "handeye_solver",
    "SolverError": "handeye_solver",
    "solve_handeye": "handeye_solver",
    "write_outputs": "report",
    "Session": "session",
    "SessionError": "session",
    "load_session": "session",
    "ValidationError": "validation",
    "evaluate_holdout": "validation",
    "holdout_split": "validation",
    "load_matrix_yaml": "validation",
    "validate_matrix": "validation",
    "validate_result": "validation",
}

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str) -> Any:  # pragma: no cover - 惰性导入
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f".{module_name}", __name__)
    return getattr(module, name)
