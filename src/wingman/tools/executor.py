"""ActionExecutor with epoch fencing, permissions, confirmations, locks, and continuous actions."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from wingman.audio.chunker import is_safe_mid_utterance_tool
from wingman.runtime.events import Event, EventType, Priority

from .base import ExecutionContext, Tool, ToolResult
from .permissions import PermissionDecision, PermissionPolicy
from .registry import HangarRegistry

_JSON_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    """Return an error string if `arguments` fails schema checks, else None."""
    if not isinstance(arguments, dict):
        return "Arguments must be a JSON object."

    required = schema.get("required", [])
    for key in required:
        if key not in arguments:
            return f"Missing required argument: {key!r}"

    props = schema.get("properties", {})
    for key, val in arguments.items():
        prop_spec = props.get(key)
        if not isinstance(prop_spec, dict):
            continue
        expected_type = prop_spec.get("type")
        if expected_type in _JSON_TYPE_MAP:
            allowed = _JSON_TYPE_MAP[expected_type]
            # bool is a subclass of int in Python; reject bool for integer/number.
            if expected_type in ("integer", "number") and isinstance(val, bool):
                return f"Argument {key!r} expected {expected_type}, got bool"
            if not isinstance(val, allowed):
                return f"Argument {key!r} expected {expected_type}, got {type(val).__name__}"
    return None


class ContinuousActionController:
    """Owns continuous actions (e.g., start_scroll/stop_scroll) outside LLM inference."""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def is_running(self, action_name: str) -> bool:
        task = self._tasks.get(action_name)
        return task is not None and not task.done()

    async def start(
        self,
        action_name: str,
        step_fn: Callable[[], Awaitable[None]],
        *,
        interval_seconds: float = 0.15,
        max_steps: int = 200,
    ) -> None:
        await self.stop(action_name)

        async def _runner() -> None:
            for _ in range(max_steps):
                await step_fn()
                await asyncio.sleep(interval_seconds)

        self._tasks[action_name] = asyncio.create_task(_runner(), name=f"continuous:{action_name}")

    async def stop(self, action_name: str) -> bool:
        task = self._tasks.pop(action_name, None)
        if task is None or task.done():
            return False
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return True

    async def stop_all(self) -> int:
        names = list(self._tasks.keys())
        stopped = 0
        for name in names:
            if await self.stop(name):
                stopped += 1
        return stopped


class ActionExecutor:
    """Enforces runtime safety gates, locks, confirmations, and Black Box logging."""

    def __init__(
        self,
        registry: HangarRegistry,
        policy: PermissionPolicy | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy or PermissionPolicy()
        self.continuous = ContinuousActionController()
        self._locks: dict[str, asyncio.Lock] = {}

    async def handle_p0_halt(self) -> int:
        """Stop all continuous actions immediately on P0 interrupt."""
        return await self.continuous.stop_all()

    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        context: ExecutionContext,
        *,
        call_epoch: int,
    ) -> ToolResult:
        t0 = time.perf_counter()

        # 1. Epoch fence
        if not context.session.is_epoch_current(call_epoch):
            return ToolResult(
                ok=False,
                summary=f"Action {tool_name!r} rejected (STALE_EPOCH {call_epoch} != {context.session.generation_epoch}).",
                warnings=["STALE_EPOCH"],
            )

        # 2. Tool lookup
        tool = self.registry.get_tool(tool_name)
        if tool is None:
            if self.registry.get_skill(tool_name) is not None:
                return ToolResult(
                    ok=False,
                    summary=f"{tool_name!r} is a Hangar skill, not a tool. Call activate_skill(skill_name={tool_name!r}) first.",
                )
            return ToolResult(ok=False, summary=f"Unknown tool: {tool_name!r}")

        # 3. Argument schema validation
        err = validate_arguments(tool.parameters, arguments)
        if err is not None:
            return ToolResult(ok=False, summary=f"Invalid arguments for {tool_name}: {err}")

        # 4. Permission & mid-utterance safety check
        if context.mid_utterance and not is_safe_mid_utterance_tool(tool.name):
            return ToolResult(
                ok=False,
                summary=f"Deferred {tool.name!r} until speech ends (mid-utterance safety gate).",
                warnings=["MID_UTTERANCE_DEFERRED"],
            )
        decision = self.policy.evaluate(tool)
        if decision == PermissionDecision.DENY:
            context.blackbox.log_audit(
                session_id=context.session.session_id,
                category="permission_denied",
                detail={"tool": tool_name, "skill": tool.skill_name},
            )
            return ToolResult(ok=False, summary=f"Permission denied for {tool_name!r} by Flight Deck policy.")

        # 5. Multi-account disambiguation
        resolved_args = dict(arguments)
        if tool.account_provider:
            requested_acc = resolved_args.get("account_id")
            resolved_acc, choices = context.accounts.resolve(tool.account_provider, requested_acc)
            if choices:
                return ToolResult(
                    ok=False,
                    summary=(
                        f"Account disambiguation required for {tool.account_provider}: "
                        f"specify one of {choices}."
                    ),
                    warnings=["ACCOUNT_DISAMBIGUATION_REQUIRED"],
                    data={"choices": choices},
                )
            if resolved_acc is not None:
                resolved_args["account_id"] = resolved_acc

        # 6. State revision validation
        expected_rev = resolved_args.get("expected_rev")
        if expected_rev is not None and int(expected_rev) != context.env_rev:
            return ToolResult(
                ok=False,
                summary=f"STALE_TARGET: expected state_rev={expected_rev}, current={context.env_rev}. Re-observe first.",
                warnings=["STALE_TARGET"],
            )

        # 7. Confirmation gate
        if decision == PermissionDecision.ASK:
            approved = await self._request_confirmation(tool, resolved_args, context)
            if not approved:
                return ToolResult(
                    ok=False,
                    summary=f"User declined confirmation for {tool_name!r}.",
                    warnings=["USER_DECLINED"],
                )

        # Re-check epoch after potential confirmation wait
        if not context.session.is_epoch_current(call_epoch):
            return ToolResult(
                ok=False,
                summary=f"Action {tool_name!r} cancelled due to newer interrupt epoch.",
                warnings=["STALE_EPOCH"],
            )

        # 8. Resource locks + execution
        if context.continuous is None:
            context.continuous = self.continuous
        await self._emit_bus(context, EventType.TOOL_STARTED, tool_name, call_epoch)
        locks = [self._get_lock(name) for name in sorted(set(tool.resource_locks))]
        result = await self._run_with_locks(locks, tool, resolved_args, context)
        result.duration_ms = (time.perf_counter() - t0) * 1000.0

        if result.tainted:
            context.turn_tainted = True

        context.blackbox.log_tool_call(
            session_id=context.session.session_id,
            epoch=call_epoch,
            tool_name=tool.name,
            tier=tool.tier.name,
            arguments=resolved_args,
            ok=result.ok,
            tainted=result.tainted,
            duration_ms=result.duration_ms,
            summary=result.summary,
        )
        await self._emit_bus(
            context,
            EventType.TOOL_COMPLETED if result.ok else EventType.TOOL_FAILED,
            tool_name,
            call_epoch,
            extra={"ok": result.ok, "duration_ms": result.duration_ms},
        )
        return result

    async def _request_confirmation(
        self,
        tool: Tool,
        arguments: dict[str, Any],
        context: ExecutionContext,
    ) -> bool:
        confirmation_id = uuid.uuid4().hex[:10]
        preview = f"{tool.name}({arguments})"
        await self._emit_bus(
            context,
            EventType.CONFIRMATION_REQUIRED,
            tool.name,
            context.session.generation_epoch,
            extra={"confirmation_id": confirmation_id, "preview": preview},
        )
        approved = False
        if context.confirm_callback is not None:
            approved = await context.confirm_callback(confirmation_id, tool.name, preview)
        context.blackbox.log_confirmation(
            session_id=context.session.session_id,
            confirmation_id=confirmation_id,
            tool_name=tool.name,
            preview=preview,
            approved=approved,
        )
        return approved

    def _get_lock(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    async def _run_with_locks(
        self,
        locks: list[asyncio.Lock],
        tool: Tool,
        arguments: dict[str, Any],
        context: ExecutionContext,
    ) -> ToolResult:
        async with contextlib.AsyncExitStack() as stack:
            for lock in locks:
                await stack.enter_async_context(lock)
            try:
                return await tool.execute(arguments, context)
            except Exception as exc:
                return ToolResult(ok=False, summary=f"Tool {tool.name!r} raised error: {exc}")

    @staticmethod
    async def _emit_bus(
        context: ExecutionContext,
        event_type: EventType,
        tool_name: str,
        epoch: int,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if context.bus is None:
            return
        payload = {"tool": tool_name, **(extra or {})}
        await context.bus.publish(
            Event(
                type=event_type,
                source="tools.executor",
                session_id=context.session.session_id,
                priority=Priority.P2_TASK_IO,
                epoch=epoch,
                payload=payload,
            )
        )
