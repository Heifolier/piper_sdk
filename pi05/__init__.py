"""π0.5 ↔ PiPER 机器人桥接。

模块：
- :mod:`pi05.obs`      观测构造（droid / piper 两种 schema）
- :mod:`pi05.actions`  动作块解码（增量 + 夹爪 + 截断）
- :mod:`pi05.client`   policy server websocket 客户端（ping 修复）
- :mod:`pi05.runner`   闭环/开环执行 CLI

安全：执行层一律经 ``robot/control.py``（单步 ≤30mm/5°、速度 ≤30%、异常回待机）；
本模块不绕过安全层。
"""
from __future__ import annotations

from pi05.actions import ActionStep, apply_joint_delta, apply_pose_delta, decode_chunk
from pi05.client import PolicyClient
from pi05.obs import ObsBundle, build_obs

__all__ = [
    "ActionStep",
    "ObsBundle",
    "PolicyClient",
    "apply_joint_delta",
    "apply_pose_delta",
    "build_obs",
    "decode_chunk",
]
