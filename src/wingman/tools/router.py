"""Cost- and reliability-ordered ToolRouter."""

from __future__ import annotations

from .base import ActionTier, Tool
from .registry import HangarRegistry


class ToolRouter:
    """Selects the lowest-cost reliable tool satisfying a request or capability."""

    def __init__(self, registry: HangarRegistry) -> None:
        self.registry = registry

    def resolve(
        self,
        candidates: list[str],
        *,
        prefer_tier: ActionTier | None = None,
    ) -> Tool | None:
        tools = [t for name in candidates if (t := self.registry.get_tool(name)) is not None]
        if not tools:
            return None
        if prefer_tier is not None:
            preferred = [t for t in tools if t.tier == prefer_tier]
            if preferred:
                return preferred[0]
        tools.sort(key=lambda t: int(t.tier))
        return tools[0]
