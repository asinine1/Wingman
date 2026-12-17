"""Built-in Interface skill connecting LFM3 to Autopilot & Fleet AgentAdapters."""

from __future__ import annotations

from typing import Any

from wingman.tools.base import ActionTier, ExecutionContext, FunctionTool, ToolResult
from wingman.tools.registry import HangarRegistry


async def _delegate_task(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    if ctx.autopilot is None:
        return ToolResult(ok=False, summary="Autopilot supervisor is not attached.")
    agent = str(args["agent"]).strip().lower()
    instruction = str(args["instruction"]).strip()
    workspace = args.get("workspace")
    try:
        task_id = await ctx.autopilot.submit_task(agent, instruction, workspace=workspace)
    except KeyError as exc:
        return ToolResult(ok=False, summary=str(exc))
    ctx.session.active_task_id = task_id
    return ToolResult(
        ok=True,
        summary=f"Submitted task {task_id} to {agent} asynchronously.",
        data={"task_id": task_id, "agent": agent},
        state_changes={"active_task_id": task_id},
    )


async def _steer_task(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    if ctx.autopilot is None:
        return ToolResult(ok=False, summary="Autopilot supervisor is not attached.")
    instruction = str(args["instruction"]).strip()
    task_id = args.get("task_id") or ctx.session.active_task_id
    try:
        resolved_id = await ctx.autopilot.steer_task(instruction, task_id=task_id)
    except KeyError as exc:
        return ToolResult(ok=False, summary=str(exc))
    ctx.session.active_task_id = resolved_id
    return ToolResult(
        ok=True,
        summary=f"Updated existing task {resolved_id} with instruction: {instruction}",
        data={"task_id": resolved_id},
    )


async def _task_status(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    if ctx.autopilot is None:
        return ToolResult(ok=False, summary="Autopilot supervisor is not attached.")
    tasks = ctx.autopilot.list_tasks()
    task_id = args.get("task_id")
    if task_id:
        rec = tasks.get(str(task_id))
        if rec is None:
            return ToolResult(ok=False, summary=f"Unknown task_id: {task_id!r}")
        return ToolResult(
            ok=True,
            summary=f"[{rec['task_id']}] {rec['agent']} status={rec['status']}: {rec.get('summary', '')}",
            data=rec,
        )
    if not tasks:
        return ToolResult(ok=True, summary="No delegated tasks recorded.")
    lines = [
        f"[{tid}] {info.get('agent')} status={info.get('status')}: {info.get('summary', '')}"
        for tid, info in sorted(tasks.items())
    ]
    return ToolResult(ok=True, summary="\n".join(lines[-8:]))


async def _cancel_task(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    if ctx.autopilot is None:
        return ToolResult(ok=False, summary="Autopilot supervisor is not attached.")
    task_id = str(args.get("task_id") or ctx.session.active_task_id or "").strip()
    if not task_id:
        return ToolResult(ok=False, summary="No task_id provided or active.")
    ok = await ctx.autopilot.cancel_task(task_id)
    if not ok:
        return ToolResult(ok=False, summary=f"Task {task_id!r} not found.")
    return ToolResult(ok=True, summary=f"Cancelled task {task_id}.")


async def _read_task_report(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    if ctx.autopilot is None:
        return ToolResult(ok=False, summary="Autopilot supervisor is not attached.")
    task_id = str(args.get("task_id") or ctx.session.active_task_id or "").strip()
    if not task_id:
        return ToolResult(ok=False, summary="No task_id provided or active.")
    report = ctx.autopilot.read_report(task_id)
    if not report:
        return ToolResult(ok=True, summary=f"No report saved yet for task {task_id}.")
    return ToolResult(ok=True, summary=report[:3000], tainted=True)


def register(registry: HangarRegistry) -> None:
    registry.register_tool(
        FunctionTool(
            name="delegate_task",
            description="Submit an asynchronous coding or research task to a Fleet agent (claude, codex, antigravity).",
            parameters={
                "type": "object",
                "properties": {
                    "agent": {"type": "string"},
                    "instruction": {"type": "string"},
                    "workspace": {"type": "string"},
                },
                "required": ["agent", "instruction"],
            },
            handler=_delegate_task,
            tier=ActionTier.API,
            skill_name="interface",
            required_permissions=frozenset({"agent.submit"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="steer_task",
            description="Attach a follow-up instruction or constraint to an existing delegated task.",
            parameters={
                "type": "object",
                "properties": {
                    "instruction": {"type": "string"},
                    "task_id": {"type": "string"},
                },
                "required": ["instruction"],
            },
            handler=_steer_task,
            tier=ActionTier.API,
            skill_name="interface",
            required_permissions=frozenset({"agent.steer"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="task_status",
            description="Check status and compact summary of delegated Fleet tasks.",
            parameters={
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
            },
            handler=_task_status,
            tier=ActionTier.API,
            skill_name="interface",
            required_permissions=frozenset({"agent.status"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="cancel_task",
            description="Cancel a running delegated Fleet task by task_id.",
            parameters={
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
            },
            handler=_cancel_task,
            tier=ActionTier.API,
            skill_name="interface",
            required_permissions=frozenset({"agent.steer"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="read_task_report",
            description="Read the full saved technical report for a delegated task.",
            parameters={
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
            },
            handler=_read_task_report,
            tier=ActionTier.API,
            skill_name="interface",
            required_permissions=frozenset({"agent.status"}),
        )
    )
