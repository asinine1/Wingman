"""Autopilot background task and trigger supervisor (outlives LFM3 residency)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from wingman.agents.adapter import (
    AgentAdapter,
    NormalizedAgentResult,
    TaskArtifactStore,
    TaskSpec,
    TaskState,
)
from wingman.agents.antigravity import AntigravityAdapter
from wingman.agents.claude import ClaudeCodeAdapter
from wingman.agents.codex import CodexAdapter
from wingman.config import QuietHoursConfig, WingmanPaths
from wingman.memory.blackbox import BlackBoxLogger
from wingman.memory.store import MemoryStore, atomic_write_text
from wingman.runtime.bus import EventBus
from wingman.runtime.events import Event, EventType, Priority
from wingman.runtime.session import ResidencyState, Session


def is_within_quiet_hours(cfg: QuietHoursConfig, now: datetime | None = None) -> bool:
    if not cfg.enabled:
        return False
    current = (now or datetime.now()).strftime("%H:%M")
    if cfg.start <= cfg.end:
        return cfg.start <= current <= cfg.end
    return current >= cfg.start or current <= cfg.end


@dataclass(slots=True)
class AutopilotJob:
    job_id: str
    name: str
    agent: str
    instruction: str
    interval_seconds: int
    enabled: bool = True
    last_run_at: float = 0.0
    workspace: str | None = None


@dataclass(slots=True)
class QueuedBriefing:
    task_id: str
    agent: str
    status: str
    summary: str
    report_path: str
    created_at: float = field(default_factory=time.time)


class AutopilotSupervisor:
    """Tracks delegated Fleet tasks and scheduled jobs independently of model residency."""

    def __init__(
        self,
        *,
        paths: WingmanPaths,
        memory: MemoryStore,
        blackbox: BlackBoxLogger,
        bus: EventBus,
        session: Session,
        quiet_hours: QuietHoursConfig | None = None,
        adapters: dict[str, AgentAdapter] | None = None,
        notifier: Callable[[str, str], None] | None = None,
    ) -> None:
        self.paths = paths
        self.memory = memory
        self.blackbox = blackbox
        self.bus = bus
        self.session = session
        self.quiet_hours = quiet_hours or QuietHoursConfig()
        self.artifacts = TaskArtifactStore(paths)
        self.adapters: dict[str, AgentAdapter] = adapters or {
            "claude": ClaudeCodeAdapter(),
            "codex": CodexAdapter(),
            "antigravity": AntigravityAdapter(),
        }
        self._notifier = notifier
        self._running_handles: dict[str, asyncio.Task[None]] = {}
        self._specs: dict[str, TaskSpec] = {}
        self.pending_briefings: list[QueuedBriefing] = []
        self.jobs_file = paths.autopilot_dir / "jobs.json"
        self._scheduler_task: asyncio.Task[None] | None = None
        self._task_seq = self._init_seq()

    def _init_seq(self) -> int:
        data = self.memory.load_tasks()
        existing = data.get("tasks", {})
        return len(existing)

    def reconcile_on_boot(self) -> list[str]:
        """Mark any orphaned running/queued tasks from a prior process as interrupted."""
        data = self.memory.load_tasks()
        tasks = data.setdefault("tasks", {})
        reconciled: list[str] = []
        for task_id, entry in tasks.items():
            if entry.get("status") in (TaskState.RUNNING.value, TaskState.QUEUED.value):
                entry["status"] = TaskState.INTERRUPTED.value
                entry["updated_at"] = time.time()
                reconciled.append(task_id)
        if reconciled:
            self.memory.save_tasks(data)
        return reconciled

    def register_adapter(self, adapter: AgentAdapter) -> None:
        self.adapters[adapter.id] = adapter

    def list_adapters(self) -> list[dict[str, Any]]:
        return [
            {
                "id": adapter.id,
                "available": adapter.is_available(),
                "supports_steer": adapter.capabilities.supports_steer,
                "supports_cancel": adapter.capabilities.supports_cancel,
            }
            for adapter in self.adapters.values()
        ]

    def list_tasks(self) -> dict[str, Any]:
        return dict(self.memory.load_tasks().get("tasks", {}))

    def get_latest_active_task_id(self, agent: str | None = None) -> str | None:
        tasks = self.list_tasks()
        candidates = [
            (tid, info)
            for tid, info in tasks.items()
            if (agent is None or info.get("agent") == agent)
        ]
        if not candidates:
            return None
        # Prefer currently running task, otherwise most recently updated.
        running = [c for c in candidates if c[1].get("status") == TaskState.RUNNING.value]
        pool = running or candidates
        pool.sort(key=lambda item: float(item[1].get("updated_at", 0.0)), reverse=True)
        return pool[0][0]

    async def submit_task(
        self,
        agent: str,
        instruction: str,
        *,
        workspace: str | None = None,
        task_id: str | None = None,
    ) -> str:
        adapter_key = agent.strip().lower()
        if adapter_key not in self.adapters:
            raise KeyError(f"Unknown Fleet agent: {agent!r}. Available: {sorted(self.adapters)}")

        if task_id is None:
            self._task_seq += 1
            task_id = f"wm-{self._task_seq:03d}"

        spec = TaskSpec(
            task_id=task_id,
            agent=adapter_key,
            instruction=instruction.strip(),
            workspace=workspace,
        )
        self._specs[task_id] = spec
        workspace_dir = self.artifacts.task_dir(task_id)
        self.artifacts.write_instructions(task_id, spec)
        self._upsert_task_record(
            task_id,
            {
                "task_id": task_id,
                "agent": adapter_key,
                "instruction": spec.instruction,
                "constraints": list(spec.constraints),
                "workspace": workspace,
                "status": TaskState.RUNNING.value,
                "summary": "Submitted and running.",
                "report_path": str(workspace_dir / "report.md"),
                "created_at": time.time(),
                "updated_at": time.time(),
            },
        )
        self.artifacts.append_event(task_id, {"type": "submitted", "agent": adapter_key, "instruction": spec.instruction})
        await self.bus.publish(
            Event(
                type=EventType.AGENT_TASK_STARTED,
                source=f"autopilot.{adapter_key}",
                session_id=self.session.session_id,
                task_id=task_id,
                priority=Priority.P4_BACKGROUND,
                payload={"agent": adapter_key, "instruction": spec.instruction},
            )
        )

        adapter = self.adapters[adapter_key]

        async def _runner() -> None:
            try:
                result = await adapter.submit(spec, workspace_dir)
                await self._on_task_finished(result)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._on_task_finished(
                    NormalizedAgentResult(
                        agent=adapter_key,
                        task_id=task_id,
                        status=TaskState.FAILED,
                        summary=f"Agent execution failed: {exc}",
                    )
                )

        self._running_handles[task_id] = asyncio.create_task(_runner(), name=f"autopilot:{task_id}")
        return task_id

    async def steer_task(self, instruction: str, *, task_id: str | None = None) -> str:
        resolved_id = task_id or self.get_latest_active_task_id()
        if resolved_id is None:
            raise KeyError("No active or recent delegated task found to steer.")

        tasks = self.list_tasks()
        record = tasks.get(resolved_id)
        if record is None:
            raise KeyError(f"Unknown task_id: {resolved_id!r}")

        adapter_key = record["agent"]
        adapter = self.adapters[adapter_key]
        spec = self._specs.get(resolved_id) or TaskSpec(
            task_id=resolved_id,
            agent=adapter_key,
            instruction=record["instruction"],
            workspace=record.get("workspace"),
            constraints=list(record.get("constraints", [])),
        )
        if instruction not in spec.constraints:
            spec.constraints.append(instruction)
        self._specs[resolved_id] = spec

        prior = self._running_handles.pop(resolved_id, None)
        if prior is not None and not prior.done():
            prior.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await prior

        workspace_dir = self.artifacts.task_dir(resolved_id)
        self.artifacts.write_instructions(resolved_id, spec)
        self.artifacts.append_event(resolved_id, {"type": "steered", "instruction": instruction})
        record["constraints"] = list(spec.constraints)
        record["status"] = TaskState.RUNNING.value
        record["summary"] = f"Steered with constraint: {instruction}"
        record["updated_at"] = time.time()
        self._upsert_task_record(resolved_id, record)

        async def _steer_runner() -> None:
            try:
                result = await adapter.steer(spec, instruction, workspace_dir)
                await self._on_task_finished(result)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._on_task_finished(
                    NormalizedAgentResult(
                        agent=adapter_key,
                        task_id=resolved_id,
                        status=TaskState.FAILED,
                        summary=f"Steer failed: {exc}",
                    )
                )

        self._running_handles[resolved_id] = asyncio.create_task(_steer_runner(), name=f"autopilot:{resolved_id}")
        return resolved_id

    async def cancel_task(self, task_id: str) -> bool:
        tasks = self.list_tasks()
        record = tasks.get(task_id)
        if record is None:
            return False

        handle = self._running_handles.pop(task_id, None)
        if handle is not None and not handle.done():
            handle.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await handle

        adapter = self.adapters.get(record["agent"])
        if adapter is not None:
            await adapter.cancel(task_id)

        record["status"] = TaskState.CANCELLED.value
        record["summary"] = "Cancelled by user."
        record["updated_at"] = time.time()
        self._upsert_task_record(task_id, record)
        self.artifacts.append_event(task_id, {"type": "cancelled"})
        return True

    def read_report(self, task_id: str) -> str:
        return self.artifacts.read_report(task_id)

    def drain_briefings(self) -> list[QueuedBriefing]:
        items = list(self.pending_briefings)
        self.pending_briefings.clear()
        return items

    async def wait_for_task(self, task_id: str, timeout: float = 30.0) -> dict[str, Any]:
        handle = self._running_handles.get(task_id)
        if handle is not None and not handle.done():
            await asyncio.wait_for(asyncio.shield(handle), timeout=timeout)
        return self.list_tasks().get(task_id, {})

    async def _on_task_finished(self, result: NormalizedAgentResult) -> None:
        self._running_handles.pop(result.task_id, None)
        tasks = self.list_tasks()
        record = tasks.get(result.task_id, {"task_id": result.task_id, "agent": result.agent})
        record["status"] = result.status.value
        record["summary"] = result.summary
        record["report_path"] = result.report_path
        record["warnings"] = list(result.warnings)
        record["updated_at"] = time.time()
        self._upsert_task_record(result.task_id, record)
        self.artifacts.write_metadata(result.task_id, record)
        self.artifacts.append_event(result.task_id, {"type": "finished", **result.to_dict()})

        ev_type = (
            EventType.AGENT_TASK_COMPLETED
            if result.status == TaskState.COMPLETED
            else EventType.AGENT_TASK_FAILED
        )
        # Note: intentionally does NOT call session.touch() so background completions never reset idle timer.
        await self.bus.publish(
            Event(
                type=ev_type,
                source=f"autopilot.{result.agent}",
                session_id=self.session.session_id,
                task_id=result.task_id,
                priority=Priority.P4_BACKGROUND,
                payload=result.to_dict(),
            )
        )

        self.pending_briefings.append(
            QueuedBriefing(
                task_id=result.task_id,
                agent=result.agent,
                status=result.status.value,
                summary=result.summary,
                report_path=result.report_path,
            )
        )
        if self.session.state == ResidencyState.DORMANT and not is_within_quiet_hours(self.quiet_hours):
            self._notify_native(
                f"Wingman Autopilot ({result.agent})",
                f"[{result.task_id}] {result.summary}",
            )

    def _upsert_task_record(self, task_id: str, record: dict[str, Any]) -> None:
        data = self.memory.load_tasks()
        data.setdefault("tasks", {})[task_id] = record
        self.memory.save_tasks(data)

    def _notify_native(self, title: str, body: str) -> None:
        if self._notifier is not None:
            self._notifier(title, body)
            return
        safe_title = title.replace('"', '\\"')
        safe_body = body.replace('"', '\\"')[:180]
        import subprocess

        subprocess.Popen(
            ["osascript", "-e", f'display notification "{safe_body}" with title "{safe_title}"'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    # --- Scheduled Jobs ---

    def load_jobs(self) -> list[AutopilotJob]:
        if not self.jobs_file.exists():
            return []
        raw = json.loads(self.jobs_file.read_text(encoding="utf-8"))
        return [AutopilotJob(**item) for item in raw.get("jobs", [])]

    def save_jobs(self, jobs: list[AutopilotJob]) -> None:
        atomic_write_text(
            self.jobs_file,
            json.dumps({"jobs": [asdict(j) for j in jobs]}, indent=2) + "\n",
        )

    def add_job(self, job: AutopilotJob) -> None:
        jobs = [j for j in self.load_jobs() if j.job_id != job.job_id]
        jobs.append(job)
        self.save_jobs(jobs)

    async def run_due_jobs(self, now: float | None = None) -> list[str]:
        current = time.time() if now is None else now
        jobs = self.load_jobs()
        launched: list[str] = []
        changed = False
        for job in jobs:
            if not job.enabled:
                continue
            if current - job.last_run_at >= job.interval_seconds:
                tid = await self.submit_task(job.agent, job.instruction, workspace=job.workspace)
                job.last_run_at = current
                launched.append(tid)
                changed = True
        if changed:
            self.save_jobs(jobs)
        return launched

    def start_scheduler(self, poll_seconds: float = 15.0) -> None:
        if self._scheduler_task is not None and not self._scheduler_task.done():
            return

        async def _loop() -> None:
            while True:
                await self.run_due_jobs()
                await asyncio.sleep(poll_seconds)

        self._scheduler_task = asyncio.create_task(_loop(), name="autopilot:scheduler")

    async def shutdown(self) -> None:
        if self._scheduler_task is not None and not self._scheduler_task.done():
            self._scheduler_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._scheduler_task
        for handle in list(self._running_handles.values()):
            if not handle.done():
                handle.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await handle
