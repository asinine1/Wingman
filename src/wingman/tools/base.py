"""Core Tool contract, ActionTier hierarchy, ExecutionContext, and AccountRegistry."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from wingman.config import WingmanPaths
    from wingman.memory.blackbox import BlackBoxLogger
    from wingman.memory.keychain import KeychainStore
    from wingman.memory.store import MemoryStore
    from wingman.runtime.bus import EventBus
    from wingman.runtime.session import Session
    from wingman.runtime.supervisor import AutopilotSupervisor
    from wingman.tools.executor import ContinuousActionController


class ActionTier(IntEnum):
    """Execution routing preference order (cheapest & most reliable first)."""

    DETERMINISTIC = 1
    API = 2
    COMPOSIO = 3
    MCP = 4
    BROWSER = 5
    AX = 6
    OCR = 7
    VLM = 8


@dataclass(slots=True)
class AccountRegistry:
    """Explicit multi-account bindings per provider (never silently substitutes accounts)."""

    accounts: dict[str, list[str]] = field(default_factory=dict)

    def add_account(self, provider: str, label: str) -> None:
        lst = self.accounts.setdefault(provider, [])
        if label not in lst:
            lst.append(label)

    def list_accounts(self, provider: str) -> list[str]:
        return list(self.accounts.get(provider, []))

    def resolve(self, provider: str, requested: str | None) -> tuple[str | None, list[str]]:
        """Resolve an account label; returns `(resolved, ambiguous_choices)`."""
        available = self.list_accounts(provider)
        if not available:
            return requested, []
        if requested is not None:
            if requested in available:
                return requested, []
            return None, available
        if len(available) == 1:
            return available[0], []
        return None, available


ConfirmCallback = Callable[[str, str, str], Awaitable[bool]]


@dataclass(slots=True)
class ExecutionContext:
    session: Session
    paths: WingmanPaths
    memory: MemoryStore
    blackbox: BlackBoxLogger
    keychain: KeychainStore
    accounts: AccountRegistry
    bus: EventBus | None = None
    autopilot: AutopilotSupervisor | None = None
    continuous: ContinuousActionController | None = None
    confirm_callback: ConfirmCallback | None = None
    env_rev: int = 0
    turn_tainted: bool = False
    active_source: str = "user"
    mid_utterance: bool = False


@dataclass(slots=True)
class ToolResult:
    ok: bool
    summary: str
    data: Any = None
    artifact_path: str | None = None
    state_changes: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    tainted: bool = False
    additional_tools: list[dict[str, Any]] = field(default_factory=list)


class Tool(Protocol):
    name: str
    description: str
    parameters: dict[str, Any]
    tier: ActionTier
    skill_name: str
    required_permissions: frozenset[str]
    requires_confirmation: bool
    account_provider: str | None
    resource_locks: tuple[str, ...]
    defer_loading: bool

    def to_schema(self) -> dict[str, Any]: ...
    async def execute(self, arguments: dict[str, Any], context: ExecutionContext) -> ToolResult: ...


ToolHandler = Callable[[dict[str, Any], ExecutionContext], Awaitable[ToolResult]]


@dataclass(slots=True)
class FunctionTool:
    """Standard declarative tool backed by an async Python handler."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    tier: ActionTier = ActionTier.API
    skill_name: str = "core"
    required_permissions: frozenset[str] = field(default_factory=frozenset)
    requires_confirmation: bool = False
    account_provider: str | None = None
    resource_locks: tuple[str, ...] = ()
    defer_loading: bool = True

    def to_schema(self) -> dict[str, Any]:
        fn: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }
        if self.defer_loading:
            fn["defer_loading"] = True
        return {"type": "function", "function": fn}

    async def execute(self, arguments: dict[str, Any], context: ExecutionContext) -> ToolResult:
        return await self.handler(arguments, context)
