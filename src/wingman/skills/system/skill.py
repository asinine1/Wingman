"""Built-in macOS system skill."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from wingman.tools.base import ActionTier, ExecutionContext, FunctionTool, ToolResult
from wingman.tools.registry import HangarRegistry


async def _get_current_time(_args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
    now = datetime.now().astimezone()
    return ToolResult(ok=True, summary=now.strftime("%Y-%m-%d %H:%M:%S %Z (%A)"))


async def _open_app(args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
    app_name = str(args["name"]).strip()
    proc = await asyncio.create_subprocess_exec(
        "open",
        "-a",
        app_name,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        err = stderr.decode("utf-8", errors="replace").strip()
        return ToolResult(ok=False, summary=f"Could not open app {app_name!r}: {err}")
    return ToolResult(ok=True, summary=f"Opened {app_name}.", state_changes={"active_app": app_name})


async def _open_url(args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
    url = str(args["url"]).strip()
    if not url.startswith(("http://", "https://")):
        return ToolResult(ok=False, summary=f"Refused non-HTTP(S) URL: {url!r}")
    proc = await asyncio.create_subprocess_exec(
        "open",
        url,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        err = stderr.decode("utf-8", errors="replace").strip()
        return ToolResult(ok=False, summary=f"Failed to open URL {url!r}: {err}")
    return ToolResult(ok=True, summary=f"Opened URL {url}.", state_changes={"opened_url": url})


async def _run_shell(args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
    command = str(args["command"]).strip()
    proc = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30.0)
    out_text = stdout.decode("utf-8", errors="replace").strip()
    err_text = stderr.decode("utf-8", errors="replace").strip()
    combined = "\n".join(part for part in (out_text, err_text) if part) or f"(exit {proc.returncode})"
    return ToolResult(
        ok=proc.returncode == 0,
        summary=combined[:2000],
        tainted=False,
    )


def register(registry: HangarRegistry) -> None:
    registry.register_tool(
        FunctionTool(
            name="get_current_time",
            description="Return the current local date and time.",
            parameters={"type": "object", "properties": {}},
            handler=_get_current_time,
            tier=ActionTier.DETERMINISTIC,
            skill_name="system",
        )
    )
    registry.register_tool(
        FunctionTool(
            name="open_app",
            description="Open a macOS application by name.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            handler=_open_app,
            tier=ActionTier.DETERMINISTIC,
            skill_name="system",
            required_permissions=frozenset({"system.open"}),
            resource_locks=("ui:active_app",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="open_url",
            description="Open an HTTP/HTTPS URL in the default browser.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            handler=_open_url,
            tier=ActionTier.DETERMINISTIC,
            skill_name="system",
            required_permissions=frozenset({"system.open"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="run_shell",
            description="Run a shell command on macOS (always requires user confirmation).",
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            handler=_run_shell,
            tier=ActionTier.API,
            skill_name="system",
            required_permissions=frozenset({"shell.exec"}),
            requires_confirmation=True,
        )
    )
