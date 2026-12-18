"""WingmanDaemon: manages session residency, inactivity dormancy, and UDS IPC."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from wingman.config import WingmanConfig
from wingman.inference.compaction import evaluate_context_pressure
from wingman.inference.engine import StreamDelta
from wingman.ipc.protocol import StateSnapshot
from wingman.ipc.server import IpcServer
from wingman.runtime.events import Event, EventType, Priority
from wingman.runtime.orchestrator import TurnOrchestrator
from wingman.runtime.session import ResidencyState, is_goodbye_utterance
from wingman.tools.permissions import PermissionDecision


class WingmanDaemon:
    """Long-lived daemon hosting TurnOrchestrator, Autopilot, and UDS NDJSON IPC."""

    def __init__(
        self,
        config: WingmanConfig,
        *,
        orchestrator: TurnOrchestrator | None = None,
        idle_poll_seconds: float = 10.0,
    ) -> None:
        self.config = config
        self.orchestrator = orchestrator or TurnOrchestrator(config)
        self.orchestrator.confirm_callback = self._confirm_over_ipc
        self.ipc = IpcServer(config.paths.socket_path)
        self.idle_poll_seconds = idle_poll_seconds
        self._pending_confirmations: dict[str, asyncio.Future[bool]] = {}
        self._active_turn_task: asyncio.Task[None] | None = None
        self._idle_watchdog_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._register_rpc()

    def _register_rpc(self) -> None:
        self.ipc.register("session.status", self._rpc_session_status)
        self.ipc.register("session.wake", self._rpc_session_wake)
        self.ipc.register("session.dormant", self._rpc_session_dormant)
        self.ipc.register("cabin.send_text", self._rpc_cabin_send_text)
        self.ipc.register("cabin.stop", self._rpc_cabin_stop)
        self.ipc.register("action.confirm", self._rpc_action_confirm)
        self.ipc.register("hangar.list", self._rpc_hangar_list)
        self.ipc.register("hangar.toggle", self._rpc_hangar_toggle)
        self.ipc.register("fleet.list", self._rpc_fleet_list)
        self.ipc.register("fleet.steer", self._rpc_fleet_steer)
        self.ipc.register("fleet.cancel", self._rpc_fleet_cancel)
        self.ipc.register("fleet.report", self._rpc_fleet_report)
        self.ipc.register("flightdeck.get", self._rpc_flightdeck_get)
        self.ipc.register("flightdeck.set_permission", self._rpc_flightdeck_set_permission)
        self.ipc.register("flightdeck.compact", self._rpc_flightdeck_compact)
        self.ipc.register("autopilot.list", self._rpc_autopilot_list)
        self.ipc.register("blackbox.query", self._rpc_blackbox_query)
        self.ipc.register("memory.list", self._rpc_memory_list)
        self.ipc.register("memory.forget", self._rpc_memory_forget)

    async def start(self, *, warmup: bool = True) -> None:
        self.orchestrator.bus.subscribe(self._forward_bus_event)
        await self.ipc.start()
        if warmup:
            await self.orchestrator.startup()
        self.orchestrator.autopilot.start_scheduler()
        self._idle_watchdog_task = asyncio.create_task(self._idle_watchdog(), name="wingman-idle-watchdog")
        await self._broadcast_state()

    async def run_forever(self, *, warmup: bool = True) -> None:
        await self.start(warmup=warmup)
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    def request_shutdown(self) -> None:
        self._stop_event.set()

    async def stop(self) -> None:
        if self._idle_watchdog_task is not None and not self._idle_watchdog_task.done():
            self._idle_watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._idle_watchdog_task
            self._idle_watchdog_task = None
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self._active_turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._active_turn_task
        for fut in self._pending_confirmations.values():
            if not fut.done():
                fut.set_result(False)
        self._pending_confirmations.clear()
        await self.ipc.stop()
        await self.orchestrator.shutdown()

    def snapshot(self, active_action: str = "") -> StateSnapshot:
        return StateSnapshot(
            residency=self.orchestrator.session.state.value,
            epoch=self.orchestrator.session.generation_epoch,
            context_tokens=self.orchestrator.engine.state.context_tokens,
            max_context_tokens=self.config.inference.max_context_tokens,
            active_memory_mb=round(self.orchestrator.engine.backend.active_memory_mb, 1),
            model_loaded=self.orchestrator.engine.is_loaded,
            router_loaded=self.orchestrator.router.is_loaded,
            active_action=active_action,
        )

    async def _broadcast_state(self, active_action: str = "") -> None:
        await self.ipc.broadcast("state.snapshot", self.snapshot(active_action=active_action).to_dict())

    async def _forward_bus_event(self, event: Event) -> None:
        if event.type in (
            EventType.AGENT_TASK_STARTED,
            EventType.AGENT_TASK_PROGRESS,
            EventType.AGENT_TASK_COMPLETED,
            EventType.AGENT_TASK_FAILED,
        ):
            await self.ipc.broadcast(
                "autopilot.update",
                {"type": str(event.type), "task_id": event.task_id, **event.payload},
            )

    async def _confirm_over_ipc(self, confirmation_id: str, tool_name: str, preview: str) -> bool:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        self._pending_confirmations[confirmation_id] = fut
        await self.ipc.broadcast(
            "cabin.confirmation_required",
            {"confirmation_id": confirmation_id, "tool": tool_name, "preview": preview},
        )
        try:
            return await asyncio.wait_for(fut, timeout=120.0)
        except asyncio.TimeoutError:
            return False
        finally:
            self._pending_confirmations.pop(confirmation_id, None)

    async def _enter_dormant(self) -> dict[str, Any]:
        if self.orchestrator.session.state == ResidencyState.DORMANT:
            return self.snapshot().to_dict()
        if self.config.session.compact_on_unload and self.orchestrator.engine.is_loaded:
            summary = self.orchestrator.memory.read_session_summary()
            self.orchestrator.memory.write_session_summary(
                summary or f"Session {self.orchestrator.session.session_id} slept cleanly."
            )
        self.orchestrator.session.enter_dormant()
        await self.orchestrator.executor.handle_p0_halt()
        await self.orchestrator.engine.unload()
        self.orchestrator.router.unload()
        await self._broadcast_state()
        return self.snapshot().to_dict()

    async def _ensure_awake(self) -> None:
        if self.orchestrator.session.state == ResidencyState.DORMANT or not self.orchestrator.engine.is_loaded:
            await self.orchestrator.startup()
        else:
            self.orchestrator.session.activate()
        await self._broadcast_state()

    async def _idle_watchdog(self) -> None:
        while True:
            await asyncio.sleep(self.idle_poll_seconds)
            if self.orchestrator.session.should_unload_for_inactivity():
                await self._enter_dormant()

    # --- JSON-RPC Handlers ---

    async def _rpc_session_status(self, _params: dict[str, Any]) -> dict[str, Any]:
        return self.snapshot().to_dict()

    async def _rpc_session_wake(self, _params: dict[str, Any]) -> dict[str, Any]:
        await self._ensure_awake()
        briefings = self.orchestrator.autopilot.drain_briefings()
        return {
            **self.snapshot().to_dict(),
            "briefings": [
                {"task_id": b.task_id, "agent": b.agent, "status": b.status, "summary": b.summary}
                for b in briefings
            ],
        }

    async def _rpc_session_dormant(self, _params: dict[str, Any]) -> dict[str, Any]:
        return await self._enter_dormant()

    async def _rpc_cabin_send_text(self, params: dict[str, Any]) -> dict[str, Any]:
        text = str(params.get("text", "")).strip()
        forced_mode = params.get("mode")
        if not text:
            raise ValueError("Missing 'text'.")

        if is_goodbye_utterance(text) and self.config.session.unload_on_goodbye:
            snap = await self._enter_dormant()
            await self.ipc.broadcast("cabin.turn_complete", {"text": "Going dormant.", "route": "BYPASS", "dormant": True})
            return snap

        # If a turn is currently running, preempt it via P0/Strategy A!
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self.orchestrator.session.bump_epoch()
            self.orchestrator.engine.request_interrupt()
            with contextlib.suppress(Exception):
                await self._active_turn_task
            await self._ensure_awake()
            await self._run_and_stream_interrupt(text)
            return self.snapshot().to_dict()

        await self._ensure_awake()
        self._active_turn_task = asyncio.create_task(self._run_and_stream_turn(text, forced_mode=forced_mode))
        await self._active_turn_task
        return self.snapshot().to_dict()

    async def _run_and_stream_turn(self, text: str, *, forced_mode: str | None = None) -> None:
        loop = asyncio.get_running_loop()

        def on_delta(delta: StreamDelta) -> None:
            if delta.spoken_delta or delta.thinking_delta:
                loop.create_task(
                    self.ipc.broadcast(
                        "cabin.delta",
                        {
                            "spoken": delta.spoken_delta,
                            "thinking": delta.thinking_delta,
                            "epoch": delta.epoch,
                        },
                    )
                )

        def on_tool(name: str, args: dict[str, Any], res: Any) -> None:
            loop.create_task(
                self.ipc.broadcast(
                    "cabin.action",
                    {"tool": name, "arguments": args, "ok": res.ok, "summary": res.summary},
                )
            )

        res = await self.orchestrator.run_turn(text, forced_mode=forced_mode, on_delta=on_delta, on_tool_result=on_tool)
        await self.ipc.broadcast(
            "cabin.turn_complete",
            {
                "user_text": text,
                "route": res.decision.outcome.value,
                "route_ms": round(res.decision.latency_ms, 2),
                "bypassed": res.bypassed,
                "spoken_text": res.outcome.spoken_text if res.outcome else "",
                "tool_events": res.tool_events,
                "interrupted": res.outcome.interrupted if res.outcome else False,
            },
        )
        pressure = evaluate_context_pressure(
            self.orchestrator.engine.state.context_tokens,
            max_tokens=self.config.inference.max_context_tokens,
            trigger_tokens=self.config.inference.compaction_trigger_tokens,
        )
        if pressure.should_compact:
            await self.orchestrator.engine.compact_context()
        await self._broadcast_state()

    async def _run_and_stream_interrupt(self, text: str) -> None:
        loop = asyncio.get_running_loop()

        def on_delta(delta: StreamDelta) -> None:
            if delta.spoken_delta or delta.thinking_delta:
                loop.create_task(
                    self.ipc.broadcast(
                        "cabin.delta",
                        {"spoken": delta.spoken_delta, "thinking": delta.thinking_delta, "epoch": delta.epoch},
                    )
                )

        res = await self.orchestrator.continue_after_interrupt(text, on_delta=on_delta)
        await self.ipc.broadcast(
            "cabin.turn_complete",
            {
                "user_text": text,
                "route": res.decision.outcome.value,
                "spoken_text": res.outcome.spoken_text if res.outcome else "",
                "tool_events": res.tool_events,
                "interrupted": False,
            },
        )
        await self._broadcast_state()

    async def _rpc_cabin_stop(self, _params: dict[str, Any]) -> dict[str, Any]:
        epoch = self.orchestrator.session.bump_epoch()
        self.orchestrator.engine.request_interrupt()
        stopped = await self.orchestrator.executor.handle_p0_halt()
        for fut in list(self._pending_confirmations.values()):
            if not fut.done():
                fut.set_result(False)
        await self.orchestrator.bus.publish(
            Event(
                type=EventType.USER_INTERRUPT,
                source="ipc.stop",
                session_id=self.orchestrator.session.session_id,
                priority=Priority.P0_CRITICAL,
                epoch=epoch,
            )
        )
        await self._broadcast_state()
        return {"epoch": epoch, "continuous_stopped": stopped}

    async def _rpc_action_confirm(self, params: dict[str, Any]) -> dict[str, Any]:
        cid = str(params["confirmation_id"])
        approved = bool(params.get("approved", False))
        fut = self._pending_confirmations.get(cid)
        if fut is not None and not fut.done():
            fut.set_result(approved)
            return {"resolved": True, "approved": approved}
        return {"resolved": False}

    async def _rpc_hangar_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {
            "skills": [
                {
                    "name": sk.manifest.name,
                    "description": sk.manifest.description,
                    "version": sk.manifest.version,
                    "enabled": sk.manifest.enabled,
                    "activated": sk.activated,
                    "trust_level": sk.manifest.trust_level,
                    "permissions": sk.manifest.permissions,
                    "tools": sk.tool_names,
                }
                for sk in self.orchestrator.registry.list_skills()
            ]
        }

    async def _rpc_hangar_toggle(self, params: dict[str, Any]) -> dict[str, Any]:
        name = str(params["name"])
        enabled = bool(params["enabled"])
        sk = self.orchestrator.registry.get_skill(name)
        if sk is None:
            raise KeyError(f"Unknown skill: {name!r}")
        sk.manifest.enabled = enabled
        if not enabled:
            sk.activated = False
        return {"name": name, "enabled": sk.manifest.enabled}

    async def _rpc_fleet_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {
            "adapters": self.orchestrator.autopilot.list_adapters(),
            "accounts": self.orchestrator.accounts.accounts,
            "mcp_servers": [
                {"name": name, "transport": cfg.transport, "enabled": cfg.enabled}
                for name, cfg in self.config.mcp.items()
            ],
        }

    async def _rpc_fleet_steer(self, params: dict[str, Any]) -> dict[str, Any]:
        tid = await self.orchestrator.autopilot.steer_task(
            str(params["instruction"]),
            task_id=params.get("task_id"),
        )
        return {"task_id": tid}

    async def _rpc_fleet_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        ok = await self.orchestrator.autopilot.cancel_task(str(params["task_id"]))
        return {"cancelled": ok}

    async def _rpc_fleet_report(self, params: dict[str, Any]) -> dict[str, Any]:
        tid = str(params["task_id"])
        return {"task_id": tid, "report": self.orchestrator.autopilot.read_report(tid)}

    async def _rpc_flightdeck_get(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {
            "model_path": self.config.inference.model_path,
            "router_model": self.config.inference.router_model,
            "router_enabled": self.config.router.enabled,
            "idle_unload_seconds": self.config.session.idle_unload_seconds,
            "max_context_tokens": self.config.inference.max_context_tokens,
            "injection_strategy": self.config.inference.injection_strategy,
            "skill_permissions": {
                k: v.value for k, v in self.orchestrator.executor.policy.skill_rules.items()
            },
        }

    async def _rpc_flightdeck_set_permission(self, params: dict[str, Any]) -> dict[str, Any]:
        skill_name = str(params["skill"])
        decision = PermissionDecision(str(params["decision"]))
        self.orchestrator.executor.policy.set_skill_rule(skill_name, decision)
        return {"skill": skill_name, "decision": decision.value}

    async def _rpc_flightdeck_compact(self, _params: dict[str, Any]) -> dict[str, Any]:
        if not self.orchestrator.engine.is_loaded:
            return {"skipped": True, "reason": "Model is dormant"}
        res = await self.orchestrator.engine.compact_context()
        await self._broadcast_state()
        return res

    async def _rpc_autopilot_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        tasks = list(self.orchestrator.autopilot.list_tasks().values())
        jobs = [
            {
                "job_id": j.job_id,
                "name": j.name,
                "agent": j.agent,
                "interval_seconds": j.interval_seconds,
                "enabled": j.enabled,
            }
            for j in self.orchestrator.autopilot.load_jobs()
        ]
        return {"tasks": tasks, "jobs": jobs}

    async def _rpc_blackbox_query(self, params: dict[str, Any]) -> dict[str, Any]:
        limit = int(params.get("limit", 25))
        query = str(params.get("query", "")).strip()
        turns = (
            self.orchestrator.blackbox.search_turns(query, limit=limit)
            if query
            else self.orchestrator.blackbox.recent_turns(limit=limit)
        )
        tool_calls = self.orchestrator.blackbox.recent_tool_calls(limit=limit)
        return {"turns": turns, "tool_calls": tool_calls}

    async def _rpc_memory_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {
            "items": self.orchestrator.memory.recall(limit=50),
            "projects": self.orchestrator.memory.list_projects(),
        }

    async def _rpc_memory_forget(self, params: dict[str, Any]) -> dict[str, Any]:
        removed = self.orchestrator.memory.forget(str(params["substring"]))
        return {"removed": removed}
