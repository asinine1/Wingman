"""Built-in semantic Browser skill wired to a configurable BrowserBackend."""

from __future__ import annotations

from typing import Any

from wingman.tools.base import ActionTier, ExecutionContext, FunctionTool, ToolResult
from wingman.tools.registry import HangarRegistry

from wingman.skills.browser.backend import AppleScriptBrowserBackend, BrowserBackend

_ACTIVE_BACKEND: BrowserBackend | None = None


def set_browser_backend(backend: BrowserBackend) -> None:
    """Override the active BrowserBackend (e.g., Shoulder, Browser MCP, or test fake)."""
    global _ACTIVE_BACKEND
    _ACTIVE_BACKEND = backend


def get_browser_backend() -> BrowserBackend:
    global _ACTIVE_BACKEND
    if _ACTIVE_BACKEND is None:
        _ACTIVE_BACKEND = AppleScriptBrowserBackend()
    return _ACTIVE_BACKEND


def _sync_obs_result(obs, ctx: ExecutionContext) -> ToolResult:
    ctx.env_rev = obs.state_rev
    return ToolResult(
        ok=True,
        summary=obs.to_compact_text(),
        tainted=True,  # Web page text is untrusted external data.
        state_changes={"url": obs.url, "tab_id": obs.tab_id, "state_rev": obs.state_rev},
    )


async def _browser_observe(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    obs = await get_browser_backend().observe(scope=args.get("scope"))
    return _sync_obs_result(obs, ctx)


async def _browser_navigate(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    url = str(args["url"]).strip()
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"
    obs = await get_browser_backend().navigate(url)
    return _sync_obs_result(obs, ctx)


async def _browser_click(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    obs = await get_browser_backend().click(int(args["element_id"]))
    return _sync_obs_result(obs, ctx)


async def _browser_type(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    obs = await get_browser_backend().type_text(int(args["element_id"]), str(args["text"]))
    return _sync_obs_result(obs, ctx)


async def _browser_scroll(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    direction = str(args.get("direction", "down"))
    amount = int(args.get("amount", 400))
    obs = await get_browser_backend().scroll(direction, amount=amount)  # type: ignore[arg-type]
    return _sync_obs_result(obs, ctx)


async def _browser_tabs(_args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
    tabs = await get_browser_backend().tabs()
    lines = [f"[{t.get('id')}] {t.get('title', t.get('url', ''))}" for t in tabs]
    return ToolResult(ok=True, summary="\n".join(lines) or "No open tabs.", tainted=True)


async def _browser_switch_tab(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    obs = await get_browser_backend().switch_tab(str(args["tab_id"]))
    return _sync_obs_result(obs, ctx)


def register(registry: HangarRegistry) -> None:
    registry.register_tool(
        FunctionTool(
            name="browser_observe",
            description="Observe the active browser tab with compact element IDs and state_rev.",
            parameters={"type": "object", "properties": {"scope": {"type": "string"}}},
            handler=_browser_observe,
            tier=ActionTier.BROWSER,
            skill_name="browser",
            required_permissions=frozenset({"browser.read"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="browser_navigate",
            description="Navigate the active browser tab to a URL.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            handler=_browser_navigate,
            tier=ActionTier.BROWSER,
            skill_name="browser",
            required_permissions=frozenset({"browser.act"}),
            resource_locks=("browser:active_tab",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="browser_click",
            description="Click an element by numeric ref ID from browser_observe.",
            parameters={
                "type": "object",
                "properties": {
                    "element_id": {"type": "integer"},
                    "expected_rev": {"type": "integer"},
                },
                "required": ["element_id"],
            },
            handler=_browser_click,
            tier=ActionTier.BROWSER,
            skill_name="browser",
            required_permissions=frozenset({"browser.act"}),
            resource_locks=("browser:active_tab",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="browser_type",
            description="Type text into an input element by numeric ref ID.",
            parameters={
                "type": "object",
                "properties": {
                    "element_id": {"type": "integer"},
                    "text": {"type": "string"},
                    "expected_rev": {"type": "integer"},
                },
                "required": ["element_id", "text"],
            },
            handler=_browser_type,
            tier=ActionTier.BROWSER,
            skill_name="browser",
            required_permissions=frozenset({"browser.act"}),
            resource_locks=("browser:active_tab",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="browser_scroll",
            description="Scroll the active webpage up, down, left, or right.",
            parameters={
                "type": "object",
                "properties": {
                    "direction": {"type": "string"},
                    "amount": {"type": "integer"},
                },
                "required": ["direction"],
            },
            handler=_browser_scroll,
            tier=ActionTier.BROWSER,
            skill_name="browser",
            required_permissions=frozenset({"browser.act"}),
            resource_locks=("browser:active_tab",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="browser_tabs",
            description="List open browser tabs.",
            parameters={"type": "object", "properties": {}},
            handler=_browser_tabs,
            tier=ActionTier.BROWSER,
            skill_name="browser",
            required_permissions=frozenset({"browser.read"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="browser_switch_tab",
            description="Switch to a browser tab by tab_id.",
            parameters={
                "type": "object",
                "properties": {"tab_id": {"type": "string"}},
                "required": ["tab_id"],
            },
            handler=_browser_switch_tab,
            tier=ActionTier.BROWSER,
            skill_name="browser",
            required_permissions=frozenset({"browser.act"}),
            resource_locks=("browser:active_tab",),
        )
    )
