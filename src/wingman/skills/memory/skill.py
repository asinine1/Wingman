"""Built-in project memory and Black Box search skill."""

from __future__ import annotations

from typing import Any

from wingman.memory.store import TaintedMemoryError
from wingman.tools.base import ActionTier, ExecutionContext, FunctionTool, ToolResult
from wingman.tools.registry import HangarRegistry


async def _save_project_note(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    project = str(args["project"]).strip()
    note = str(args["note"]).strip()
    try:
        path = ctx.memory.save_project_note(
            project,
            note,
            source=ctx.active_source,
            turn_tainted=ctx.turn_tainted,
            confirmed=False,
        )
        return ToolResult(ok=True, summary=f"Saved note to {path.name}.")
    except TaintedMemoryError as exc:
        return ToolResult(ok=False, summary=str(exc), warnings=["TAINTED_MEMORY_BLOCKED"])


async def _list_projects(_args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    projects = ctx.memory.list_projects()
    if not projects:
        return ToolResult(ok=True, summary="No project memory files yet.")
    return ToolResult(ok=True, summary="Projects: " + ", ".join(projects))


async def _search_blackbox(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    query = str(args["query"]).strip()
    rows = ctx.blackbox.search_turns(query, limit=int(args.get("limit", 5)))
    if not rows:
        return ToolResult(ok=True, summary=f"No Black Box turns matched {query!r}.")
    formatted = [
        f"[{r['route']}] User: {r['user_text']} -> Wingman: {r['assistant_text'][:160]}"
        for r in rows
    ]
    return ToolResult(ok=True, summary="\n".join(formatted))


def register(registry: HangarRegistry) -> None:
    registry.register_tool(
        FunctionTool(
            name="save_project_note",
            description="Save a durable note under a project name in memory/projects/.",
            parameters={
                "type": "object",
                "properties": {
                    "project": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["project", "note"],
            },
            handler=_save_project_note,
            tier=ActionTier.DETERMINISTIC,
            skill_name="memory",
            required_permissions=frozenset({"memory.write"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="list_projects",
            description="List saved project memory files.",
            parameters={"type": "object", "properties": {}},
            handler=_list_projects,
            tier=ActionTier.DETERMINISTIC,
            skill_name="memory",
        )
    )
    registry.register_tool(
        FunctionTool(
            name="search_blackbox",
            description="Search past conversation turns in Black Box history.db.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=_search_blackbox,
            tier=ActionTier.DETERMINISTIC,
            skill_name="memory",
            required_permissions=frozenset({"blackbox.read"}),
        )
    )
