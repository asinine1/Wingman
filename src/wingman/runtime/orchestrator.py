"""TurnOrchestrator: coordinates ModeRouter, InferenceEngine, Hangar, ActionExecutor, and Black Box."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wingman.config import WingmanConfig
from wingman.inference.engine import GenerationOutcome, InferenceEngine, StreamDelta
from wingman.inference.router import DeterministicAction, ModeRouter, RouteDecision, RouteOutcome
from wingman.memory.blackbox import BlackBoxLogger
from wingman.memory.keychain import KeychainStore
from wingman.memory.store import MemoryStore
from wingman.runtime.bus import EventBus
from wingman.runtime.events import Event, EventType, Priority
from wingman.runtime.session import Session
from wingman.runtime.supervisor import AutopilotSupervisor
from wingman.skills.core_tools import register_core_tools
from wingman.tools.base import AccountRegistry, ConfirmCallback, ExecutionContext
from wingman.tools.executor import ActionExecutor
from wingman.tools.mcp_client import McpClientManager
from wingman.tools.permissions import PermissionPolicy
from wingman.tools.registry import HangarRegistry

BASE_SYSTEM_TEMPLATE = """You are Wingman, a concise, responsive local personal intelligence assistant on macOS.
You may receive mid-generation [EVENT: ...] interruptions from the user; immediately adapt without repeating superseded steps.

Hangar skill index (these are skill packages, NOT callable tool names):
{hangar_index}

To load a skill's tools, first call `activate_skill` with `skill_name` (e.g., `activate_skill(skill_name="system")`).
Keep spoken responses brief and accurate. Never claim an action succeeded unless its tool output confirms it."""


@dataclass(slots=True)
class TurnResult:
    decision: RouteDecision
    outcome: GenerationOutcome | None
    bypassed: bool = False
    deterministic_action: DeterministicAction | None = None
    tool_events: list[dict[str, Any]] = field(default_factory=list)


class TurnOrchestrator:
    """Wires InferenceEngine + ModeRouter + Hangar + ActionExecutor + Memory/BlackBox."""

    def __init__(
        self,
        config: WingmanConfig,
        *,
        engine: InferenceEngine | None = None,
        router: ModeRouter | None = None,
        bus: EventBus | None = None,
        keychain: KeychainStore | None = None,
        policy: PermissionPolicy | None = None,
        confirm_callback: ConfirmCallback | None = None,
        mcp_manager: McpClientManager | None = None,
        autopilot: AutopilotSupervisor | None = None,
    ) -> None:
        self.config = config
        self.config.paths.ensure_directories()
        self.bus = bus or EventBus()
        self.session = Session(idle_unload_seconds=config.session.idle_unload_seconds)
        self.memory = MemoryStore(config.paths)
        self.blackbox = BlackBoxLogger.from_paths(config.paths)
        self.keychain = keychain or KeychainStore()
        self.accounts = AccountRegistry(accounts=dict(config.accounts))
        self.autopilot = autopilot or AutopilotSupervisor(
            paths=config.paths,
            memory=self.memory,
            blackbox=self.blackbox,
            bus=self.bus,
            session=self.session,
            quiet_hours=config.quiet_hours,
        )

        self.registry = HangarRegistry()
        self.mcp = mcp_manager or McpClientManager(config.paths, config.mcp)
        register_core_tools(self.registry, mcp_manager=self.mcp)

        builtin_skills = Path(__file__).resolve().parents[1] / "skills"
        self.registry.discover_directory(builtin_skills, trust_level="builtin")
        self.registry.discover_directory(config.paths.skills_dir, trust_level="untrusted")

        self.executor = ActionExecutor(self.registry, policy=policy)
        self.router = router or ModeRouter(
            model_id=config.inference.router_model,
            enabled=config.router.enabled,
            deterministic_fast_path=config.router.deterministic_fast_path,
        )
        self.engine = engine or InferenceEngine(config.inference)
        self.confirm_callback = confirm_callback

    def build_system_prompt(self) -> str:
        prompt = BASE_SYSTEM_TEMPLATE.format(hangar_index=self.registry.format_hangar_index())
        mem_preview = self.memory.recall(limit=6)
        if mem_preview:
            prompt += "\n\nKnown user preferences/context:\n" + "\n".join(f"- {m}" for m in mem_preview)
        return prompt

    async def startup(self) -> dict[str, Any]:
        self.session.activate()
        reconciled = self.autopilot.reconcile_on_boot()
        router_ms = self.router.load() if self.router.enabled else 0.0
        warm = await self.engine.warmup(
            self.build_system_prompt(),
            tools=self.registry.core_tool_schemas(),
        )
        return {"router_ms": router_ms, "reconciled_tasks": reconciled, **warm}

    async def shutdown(self) -> None:
        self.session.enter_dormant()
        await self.executor.handle_p0_halt()
        await self.autopilot.shutdown()
        await self.mcp.close_all()
        await self.engine.unload()
        self.router.unload()
        self.engine.close()
        self.blackbox.close()

    def make_context(self, *, mid_utterance: bool = False) -> ExecutionContext:
        return ExecutionContext(
            session=self.session,
            paths=self.config.paths,
            memory=self.memory,
            blackbox=self.blackbox,
            keychain=self.keychain,
            accounts=self.accounts,
            bus=self.bus,
            autopilot=self.autopilot,
            confirm_callback=self.confirm_callback,
            mid_utterance=mid_utterance,
        )

    async def run_turn(
        self,
        text: str,
        *,
        forced_mode: str | None = None,
        mid_utterance: bool = False,
        on_delta: Callable[[StreamDelta], None] | None = None,
        on_tool_result: Callable[[str, dict[str, Any], Any], None] | None = None,
        max_tool_rounds: int = 6,
    ) -> TurnResult:
        await self.bus.publish(
            Event(
                type=EventType.TEXT_INPUT,
                source="cabin",
                session_id=self.session.session_id,
                epoch=self.session.generation_epoch,
                payload={"text": text},
            )
        )

        decision = self.router.route(text)
        if decision.outcome == RouteOutcome.BYPASS_DETERMINISTIC and forced_mode is None:
            self.session.bump_epoch()
            await self.executor.handle_p0_halt()
            self.blackbox.log_turn(
                session_id=self.session.session_id,
                epoch=self.session.generation_epoch,
                user_text=text,
                route=f"BYPASS:{decision.deterministic_action}",
                route_ms=decision.latency_ms,
                assistant_text="",
                prefill_ms=0.0,
                decode_tps=0.0,
                context_tokens=self.engine.state.context_tokens,
            )
            return TurnResult(
                decision=decision,
                outcome=None,
                bypassed=True,
                deterministic_action=decision.deterministic_action,
            )

        mode = forced_mode or ("THINK" if decision.outcome == RouteOutcome.THINK else "DIRECT")
        self.session.touch()
        epoch = self.session.generation_epoch
        ctx = self.make_context(mid_utterance=mid_utterance)

        outcome = await self.engine.generate_user_turn(
            text,
            mode=mode,  # type: ignore[arg-type]
            epoch=epoch,
            on_delta=on_delta,
        )
        return await self._finish_tool_loop(
            text=text,
            decision=decision,
            outcome=outcome,
            ctx=ctx,
            epoch=epoch,
            on_delta=on_delta,
            on_tool_result=on_tool_result,
            max_tool_rounds=max_tool_rounds,
        )

    async def continue_after_interrupt(
        self,
        interrupt_text: str,
        *,
        prior_spoken_prefix: str = "",
        on_delta: Callable[[StreamDelta], None] | None = None,
        on_tool_result: Callable[[str, dict[str, Any], Any], None] | None = None,
        max_tool_rounds: int = 6,
    ) -> TurnResult:
        decision = self.router.route(interrupt_text)
        if decision.outcome == RouteOutcome.BYPASS_DETERMINISTIC:
            self.session.bump_epoch()
            await self.executor.handle_p0_halt()
            return TurnResult(
                decision=decision,
                outcome=None,
                bypassed=True,
                deterministic_action=decision.deterministic_action,
            )

        mode = "THINK" if decision.outcome == RouteOutcome.THINK else "DIRECT"
        epoch = self.session.generation_epoch
        ctx = self.make_context()
        outcome = await self.engine.inject_event_and_generate(
            "USER_INTERRUPT",
            interrupt_text,
            mode=mode,  # type: ignore[arg-type]
            epoch=epoch,
            prior_spoken_prefix=prior_spoken_prefix,
            on_delta=on_delta,
        )
        return await self._finish_tool_loop(
            text=f"[INTERRUPT] {interrupt_text}",
            decision=decision,
            outcome=outcome,
            ctx=ctx,
            epoch=epoch,
            on_delta=on_delta,
            on_tool_result=on_tool_result,
            max_tool_rounds=max_tool_rounds,
        )

    async def _finish_tool_loop(
        self,
        *,
        text: str,
        decision: RouteDecision,
        outcome: GenerationOutcome,
        ctx: ExecutionContext,
        epoch: int,
        on_delta: Callable[[StreamDelta], None] | None,
        on_tool_result: Callable[[str, dict[str, Any], Any], None] | None,
        max_tool_rounds: int,
    ) -> TurnResult:
        tool_events: list[dict[str, Any]] = []
        rounds = 0

        while not outcome.interrupted and outcome.tool_calls and rounds < max_tool_rounds:
            rounds += 1
            results_payload: list[dict[str, Any]] = []
            extra_tools: list[dict[str, Any]] = []

            for tc in outcome.tool_calls:
                res = await self.executor.execute(
                    tc["name"],
                    tc.get("arguments", {}),
                    ctx,
                    call_epoch=epoch,
                )
                tool_events.append(
                    {
                        "name": tc["name"],
                        "arguments": tc.get("arguments", {}),
                        "ok": res.ok,
                        "summary": res.summary,
                    }
                )
                if on_tool_result is not None:
                    on_tool_result(tc["name"], tc.get("arguments", {}), res)
                results_payload.append({"tool": tc["name"], "ok": res.ok, "result": res.summary})
                if res.additional_tools:
                    extra_tools.extend(res.additional_tools)

            if not self.session.is_epoch_current(epoch):
                break

            payload_arg: dict[str, Any] | str = (
                results_payload[0] if len(results_payload) == 1 else {"results": results_payload}
            )
            outcome = await self.engine.inject_tool_result_and_generate(
                payload_arg,
                additional_tools=extra_tools or None,
                mode="DIRECT",
                epoch=epoch,
                on_delta=on_delta,
            )

        if not outcome.interrupted:
            self.blackbox.log_turn(
                session_id=self.session.session_id,
                epoch=epoch,
                user_text=text,
                route=decision.outcome.value,
                route_ms=decision.latency_ms,
                assistant_text=outcome.spoken_text,
                prefill_ms=outcome.prefill_ms,
                decode_tps=outcome.decode_tps,
                context_tokens=self.engine.state.context_tokens,
            )
        return TurnResult(decision=decision, outcome=outcome, tool_events=tool_events)
