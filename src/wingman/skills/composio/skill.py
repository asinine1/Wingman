"""Optional Composio multi-account Fleet scaffold."""

from __future__ import annotations

from typing import Any

from wingman.tools.base import ActionTier, ExecutionContext, FunctionTool, ToolResult
from wingman.tools.registry import HangarRegistry


async def _composio_status(_args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    api_key = ctx.keychain.get("composio.api_key")
    accounts = ctx.accounts.accounts
    if not api_key:
        return ToolResult(
            ok=True,
            summary=(
                "Composio is optional and currently unconfigured (no 'composio.api_key' in Keychain). "
                f"Configured account labels: {accounts or 'none'}."
            ),
        )
    return ToolResult(
        ok=True,
        summary=f"Composio Keychain credential present. Configured accounts: {accounts or 'none'}.",
    )


def register(registry: HangarRegistry) -> None:
    registry.register_tool(
        FunctionTool(
            name="composio_status",
            description="Check whether optional Composio credentials and service accounts are configured.",
            parameters={"type": "object", "properties": {}},
            handler=_composio_status,
            tier=ActionTier.COMPOSIO,
            skill_name="composio",
            required_permissions=frozenset({"composio.read"}),
        )
    )
