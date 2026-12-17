"""Generic native MCP client supporting stdio and HTTP transports with schema caching."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from wingman.config import McpServerConfig, WingmanPaths
from wingman.memory.store import atomic_write_text

from .base import ActionTier, ExecutionContext, FunctionTool, ToolResult


@dataclass(frozen=True, slots=True)
class McpToolDescriptor:
    server: str
    name: str
    description: str
    input_schema: dict[str, Any]


class McpTransport(Protocol):
    async def connect(self) -> None: ...
    async def close(self) -> None: ...
    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any: ...


class StdioMcpTransport:
    """Line-delimited JSON-RPC 2.0 client over a managed local subprocess."""

    def __init__(self, config: McpServerConfig) -> None:
        self.config = config
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._next_id = 0

    async def connect(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        if not self.config.command:
            raise ValueError(f"MCP stdio server {self.config.name!r} has no command configured.")
        cmd = [self.config.command, *self.config.args]
        if not self.config.args and " " in self.config.command:
            cmd = shlex.split(self.config.command)
        env = {**os.environ, **self.config.env}
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        await self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "wingman", "version": "0.1.0"},
            },
        )
        await self._send_notification("notifications/initialized", {})

    async def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        self._proc = None

    async def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        line = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        self._proc.stdin.write(line.encode("utf-8"))
        await self._proc.stdin.drain()

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        async with self._lock:
            if self._proc is None or self._proc.returncode is not None:
                if method != "initialize":
                    await self.connect()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._next_id += 1
            req_id = self._next_id
            payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
            self._proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
            await self._proc.stdin.drain()

            async def _read_matching() -> Any:
                assert self._proc is not None and self._proc.stdout is not None
                while True:
                    raw_line = await self._proc.stdout.readline()
                    if not raw_line:
                        raise ConnectionError(f"MCP server {self.config.name!r} closed stdout.")
                    text = raw_line.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    msg = json.loads(text)
                    if msg.get("id") != req_id:
                        continue
                    if "error" in msg and msg["error"] is not None:
                        raise RuntimeError(f"MCP error from {self.config.name}: {msg['error']}")
                    return msg.get("result")

            return await asyncio.wait_for(_read_matching(), timeout=self.config.timeout_seconds)


class HttpMcpTransport:
    """JSON-RPC 2.0 client over HTTP POST (Streamable HTTP / JSON response)."""

    def __init__(self, config: McpServerConfig) -> None:
        self.config = config
        self._client: httpx.AsyncClient | None = None
        self._next_id = 0

    async def connect(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.config.timeout_seconds)
        await self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "wingman", "version": "0.1.0"},
            },
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.config.timeout_seconds)
        self._next_id += 1
        req_id = self._next_id
        resp = await self._client.post(
            self.config.url,
            json={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}},
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        msg = resp.json()
        if "error" in msg and msg["error"] is not None:
            raise RuntimeError(f"MCP HTTP error from {self.config.name}: {msg['error']}")
        return msg.get("result")


class McpClientManager:
    """Manages MCP server lifecycles, schema caching, and lazy Wingman Tool wrappers."""

    def __init__(
        self,
        paths: WingmanPaths,
        servers: dict[str, McpServerConfig] | None = None,
        *,
        transports: dict[str, McpTransport] | None = None,
    ) -> None:
        self.paths = paths
        self.servers = dict(servers or {})
        self.cache_file: Path = paths.cache_dir / "mcp_schemas.json"
        self._transports: dict[str, McpTransport] = dict(transports or {})
        self._cached: dict[str, list[McpToolDescriptor]] = self._load_cache()

    def _load_cache(self) -> dict[str, list[McpToolDescriptor]]:
        if not self.cache_file.exists():
            return {}
        raw = json.loads(self.cache_file.read_text(encoding="utf-8"))
        out: dict[str, list[McpToolDescriptor]] = {}
        for server, items in raw.items():
            out[server] = [
                McpToolDescriptor(
                    server=server,
                    name=item["name"],
                    description=item.get("description", ""),
                    input_schema=item.get("inputSchema", {"type": "object", "properties": {}}),
                )
                for item in items
            ]
        return out

    def _save_cache(self) -> None:
        serializable = {
            server: [
                {
                    "name": d.name,
                    "description": d.description,
                    "inputSchema": d.input_schema,
                }
                for d in items
            ]
            for server, items in self._cached.items()
        }
        atomic_write_text(self.cache_file, json.dumps(serializable, indent=2, sort_keys=True) + "\n")

    def _get_transport(self, server_name: str) -> McpTransport:
        if server_name in self._transports:
            return self._transports[server_name]
        cfg = self.servers.get(server_name)
        if cfg is None:
            raise KeyError(f"Unknown MCP server: {server_name!r}")
        if not cfg.enabled:
            raise PermissionError(f"MCP server {server_name!r} is disabled in config.")
        transport: McpTransport = (
            HttpMcpTransport(cfg) if cfg.transport == "http" else StdioMcpTransport(cfg)
        )
        self._transports[server_name] = transport
        return transport

    async def discover_tools(self, server_name: str, *, refresh: bool = False) -> list[McpToolDescriptor]:
        if not refresh and server_name in self._cached:
            return list(self._cached[server_name])
        transport = self._get_transport(server_name)
        await transport.connect()
        res = await transport.request("tools/list", {})
        descriptors = [
            McpToolDescriptor(
                server=server_name,
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {"type": "object", "properties": {}}),
            )
            for t in (res or {}).get("tools", [])
        ]
        self._cached[server_name] = descriptors
        self._save_cache()
        return descriptors

    async def call_tool(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> Any:
        transport = self._get_transport(server_name)
        await transport.connect()
        return await transport.request("tools/call", {"name": tool_name, "arguments": arguments})

    def build_tools(self, server_name: str, descriptors: list[McpToolDescriptor]) -> list[FunctionTool]:
        tools: list[FunctionTool] = []
        for desc in descriptors:
            qualified = f"mcp_{server_name}__{desc.name}"

            async def _handler(
                args: dict[str, Any],
                _ctx: ExecutionContext,
                _srv: str = server_name,
                _tool: str = desc.name,
            ) -> ToolResult:
                raw = await self.call_tool(_srv, _tool, args)
                content = (raw or {}).get("content", [])
                text_parts = [
                    item.get("text", json.dumps(item))
                    for item in content
                    if isinstance(item, dict)
                ]
                summary = "\n".join(text_parts) if text_parts else json.dumps(raw)
                return ToolResult(
                    ok=not bool((raw or {}).get("isError", False)),
                    summary=summary[:2500],
                    data=raw,
                    tainted=True,  # External MCP outputs are untrusted data.
                )

            tools.append(
                FunctionTool(
                    name=qualified,
                    description=f"[MCP:{server_name}] {desc.description}",
                    parameters=desc.input_schema,
                    handler=_handler,
                    tier=ActionTier.MCP,
                    skill_name=f"mcp:{server_name}",
                    required_permissions=frozenset({f"mcp.{server_name}"}),
                    defer_loading=True,
                )
            )
        return tools

    async def close_all(self) -> None:
        for transport in self._transports.values():
            await transport.close()
