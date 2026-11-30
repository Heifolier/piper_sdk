#!/usr/bin/env python3
"""π0.5 policy server 客户端（websocket）。

要点（都是现场实测踩过的坑）：
1. **必须关闭 keepalive ping**：首次推理要 torch.compile/autotune 约 6.5s，会阻塞服务端
   事件循环，默认 20s ping 超时会报 ``keepalive ping failed``。
2. 连接后服务端先发一帧 metadata（msgpack），再进入请求/响应。
3. 请求/响应都是 msgpack + numpy 自定义扩展。
"""
from __future__ import annotations

import time
from typing import Any

import websockets.sync.client as _wsc

from pi05.msgpack_numpy import Packer, unpackb


class PolicyClient:
    """最小 websocket policy 客户端（同步）。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        ping_interval: float | None = None,
        close_timeout: float = 180.0,
        connect_retries: int = 3,
        retry_delay_s: float = 3.0,
    ) -> None:
        self._uri = f"ws://{host}:{port}" if not host.startswith("ws") else host
        self._packer = Packer()
        self._ping_interval = ping_interval
        self._close_timeout = close_timeout
        self._retries = max(1, int(connect_retries))
        self._retry_delay_s = retry_delay_s
        self.metadata: dict[str, Any] = {}
        self._ws = None
        self._connect()

    def _connect(self) -> None:
        last_exc: BaseException | None = None
        for attempt in range(self._retries):
            try:
                self._ws = _wsc.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    ping_interval=self._ping_interval,
                    close_timeout=self._close_timeout,
                )
                self.metadata = unpackb(self._ws.recv())
                return
            except ConnectionRefusedError as exc:
                last_exc = exc
                if attempt < self._retries - 1:
                    time.sleep(self._retry_delay_s)
        raise RuntimeError(f"无法连接 policy server {self._uri}: {last_exc}")

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """发送一次观测，返回服务端动作块（含 actions / 计时字段）。"""
        assert self._ws is not None
        self._ws.send(self._packer.pack(obs))
        resp = self._ws.recv()
        if isinstance(resp, str):
            raise RuntimeError(f"推理服务返回错误:\n{resp}")
        return unpackb(resp)

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            finally:
                self._ws = None

    def __enter__(self) -> "PolicyClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
