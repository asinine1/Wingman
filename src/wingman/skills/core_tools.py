"""Always-loaded core Wingman meta-tools (Hangar activation & memory)."""

from __future__ import annotations

from typing import Any

from wingman.memory.store import TaintedMemoryError
from wingman.tools.base import ActionTier, ExecutionContext, FunctionTool, ToolResult
from wingman.tools.mcp_client import McpClientManager
from wingman.tools.registry import HangarRegistry


def register_core_tools(
    registry: HangarRegistry,
    *,
    mcp_manager: McpClientManager | None = None,
) -> None:
    """Register always-loaded core tools (`defer_loading=False`)."""

    async def _activate_skill(args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
        name = str(args["skill_name"]).strip()
        try:
            loaded, additional = registry.activate_skill(name)
        except KeyError as exc:
            return ToolResult(ok=False, summary=str(exc))
        except PermissionError as exc:
            return ToolResult(ok=False, summary=str(exc))

        guide = loaded.skill_md.strip() or f"Skill {name} activated."
        tool_names = [t["function"]["name"] for t in additional]
        summary = f"Activated skill '{name}' (tools: {tool_names}).\n\n{guide}"
        return ToolResult(
            ok=True,
            summary=summary,
            additional_tools=additional,
            state_changes={"activated_skill": name},
        )

    async def _memory_remember(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
        fact = str(args["fact"]).strip()
        try:
            ctx.memory.remember(
                fact,
                source=ctx.active_source,
                turn_tainted=ctx.turn_tainted,
                confirmed=False,
            )
            return ToolResult(ok=True, summary=f"Saved to durable memory: {fact}")
        except TaintedMemoryError:
            # Allow saving if user explicitly confirms via executor confirmation callback.
            if ctx.confirm_callback is not None:
                approved = await ctx.confirm_callback(
                    "mem-tainted",
                    "memory_remember",
                    f"Save fact while turn has untrusted external data: {fact!r}",
                )
                if approved:
                    ctx.memory.remember(
                        fact,
                        source="user",
                        turn_tainted=ctx.turn_tainted,
                        confirmed=True,
                    )
                    return ToolResult(ok=True, summary=f"Confirmed and saved to durable memory: {fact}")
            return ToolResult(
                ok=False,
                summary="Blocked saving to durable memory because current turn contains untrusted tool data.",
                warnings=["TAINTED_MEMORY_BLOCKED"],
            )

    async def _memory_recall(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
        query = str(args.get("query", ""))
        hits = ctx.memory.recall(query, limit=int(args.get("limit", 8)))
        if not hits:
            return ToolResult(ok=True, summary="No matching memories found.")
        return ToolResult(ok=True, summary="Matching memories:\n" + "\n".join(f"- {h}" for h in hits))

    registry.register_tool(
        FunctionTool(
            name="activate_skill",
            description="Activate a Hangar skill by name to load its instructions and tools.",
            parameters={
                "type": "object",
                "properties": {"skill_name": {"type": "string"}},
                "required": ["skill_name"],
            },
            handler=_activate_skill,
            tier=ActionTier.DETERMINISTIC,
            skill_name="core",
            defer_loading=False,
        )
    )
    registry.register_tool(
        FunctionTool(
            name="memory_remember",
            description="Save a durable user preference, fact, or recurring workflow to memory.md.",
            parameters={
                "type": "object",
                "properties": {"fact": {"type": "string"}},
                "required": ["fact"],
            },
            handler=_memory_remember,
            tier=ActionTier.DETERMINISTIC,
            skill_name="core",
            defer_loading=False,
        )
    )
    registry.register_tool(
        FunctionTool(
            name="memory_recall",
            description="Search persistent memory and project notes.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
            handler=_memory_recall,
            tier=ActionTier.DETERMINISTIC,
            skill_name="core",
            defer_loading=False,
        )
    )

    if mcp_manager is not None:
        async def _mcp_connect(args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
            srv = str(args["server_name"]).strip()
            if not mcp_manager.servers:
                return ToolResult(ok=False, summary="No MCP servers are configured yet in Fleet.")
            try:
                descriptors = await mcp_manager.discover_tools(srv, refresh=bool(args.get("refresh", False)))
            except Exception as exc:
                return ToolResult(ok=False, summary=f"Failed to connect MCP server {srv!r}: {exc}")
            tools = mcp_manager.build_tools(srv, descriptors)
            for t in tools:
                registry.register_tool(t)
            schemas = []
            for t in tools:
                s = t.to_schema()
                s["function"].pop("defer_loading", None)
                schemas.append(s)
            return ToolResult(
                ok=True,
                summary=f"Connected MCP server '{srv}' with {len(tools)} tools.",
                additional_tools=schemas,
            )

        registry.register_tool(
            FunctionTool(
                name="mcp_connect",
                description="Connect and load tools from a configured Fleet MCP server.",
                parameters={
                    "type": "object",
                    "properties": {
                        "server_name": {"type": "string"},
                        "refresh": {"type": "boolean"},
                    },
                    "required": ["server_name"],
                },
                handler=_mcp_connect,
                tier=ActionTier.MCP,
                skill_name="core",
                defer_loading=not bool(mcp_manager.servers),
            )
        )
