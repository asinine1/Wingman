"""Unix Domain Socket NDJSON IPC server exposing Wingman runtime to Wingman.app."""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .protocol import RpcRequest, format_rpc_response, format_stream_notification

RpcHandler = Callable[[dict[str, Any]], Awaitable[Any]]


class IpcServer:
    """Local-only UDS server (`0600`) speaking NDJSON JSON-RPC 2.0 + server push events."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        self._handlers: dict[str, RpcHandler] = {}
        self._clients: set[asyncio.StreamWriter] = set()
        self._server: asyncio.AbstractServer | None = None

    def register(self, method: str, handler: RpcHandler) -> None:
        self._handlers[method] = handler

    async def start(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            self.socket_path.unlink()
        self._server = await asyncio.start_unix_server(
            self._handle_client,
            path=str(self.socket_path),
        )
        os.chmod(self.socket_path, 0o600)

    async def stop(self) -> None:
        for writer in list(self._clients):
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
        self._clients.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self.socket_path.exists():
            self.socket_path.unlink()

    async def broadcast(self, event_name: str, data: dict[str, Any]) -> None:
        if not self._clients:
            return
        line = format_stream_notification(event_name, data).encode("utf-8")
        dead: list[asyncio.StreamWriter] = []
        for writer in list(self._clients):
            try:
                writer.write(line)
                await writer.drain()
            except Exception:
                dead.append(writer)
        for writer in dead:
            self._clients.discard(writer)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._clients.add(writer)
        try:
            while True:
                raw_line = await reader.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                req_id = ""
                try:
                    req = RpcRequest.from_json_line(line)
                    req_id = req.id
                    handler = self._handlers.get(req.method)
                    if handler is None:
                        resp = format_rpc_response(req_id, error=f"Unknown method: {req.method}")
                    else:
                        result = await handler(req.params)
                        resp = format_rpc_response(req_id, result)
                except Exception as exc:
                    resp = format_rpc_response(req_id, error=str(exc))

                writer.write(resp.encode("utf-8"))
                await writer.drain()
        finally:
            self._clients.discard(writer)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
