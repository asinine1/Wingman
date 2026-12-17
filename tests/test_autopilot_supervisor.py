import asyncio
from datetime import datetime
from pathlib import Path

import pytest

from wingman.agents.adapter import AgentCapabilities, NormalizedAgentResult, TaskSpec, TaskState
from wingman.config import QuietHoursConfig, WingmanPaths
from wingman.memory.blackbox import BlackBoxLogger
from wingman.memory.keychain import InMemorySecretBackend, KeychainStore
from wingman.memory.store import MemoryStore
from wingman.runtime.bus import EventBus
from wingman.runtime.events import EventType
from wingman.runtime.session import Session
from wingman.runtime.supervisor import AutopilotJob, AutopilotSupervisor, is_within_quiet_hours
from wingman.tools.base import AccountRegistry, ExecutionContext
from wingman.tools.executor import ActionExecutor
from wingman.tools.registry import HangarRegistry


class _FakeAgentAdapter:
    id = "codex"
    capabilities = AgentCapabilities(supports_steer=True, supports_cancel=True)

    def __init__(self) -> None:
        self.submitted: list[TaskSpec] = []
        self.steered: list[tuple[str, str]] = []
        self.cancelled: list[str] = []

    def is_available(self) -> bool:
        return True

    async def submit(self, task: TaskSpec, workspace_dir: Path) -> NormalizedAgentResult:
        self.submitted.append(task)
        await asyncio.sleep(0.02)
        report = workspace_dir / "report.md"
        report.write_text("# Full Codex Report\nSession refresh fixed.\n", encoding="utf-8")
        return NormalizedAgentResult(
            agent="codex",
            task_id=task.task_id,
            status=TaskState.COMPLETED,
            summary="Fixed auth session refresh.",
            report_path=str(report),
        )

    async def steer(self, task: TaskSpec, instruction: str, workspace_dir: Path) -> NormalizedAgentResult:
        self.steered.append((task.task_id, instruction))
        report = workspace_dir / "report.md"
        report.write_text(
            f"# Steered Report\nConstraints: {task.constraints}\n",
            encoding="utf-8",
        )
        return NormalizedAgentResult(
            agent="codex",
            task_id=task.task_id,
            status=TaskState.COMPLETED,
            summary="Fixed auth without changing DB schema.",
            report_path=str(report),
        )

    async def cancel(self, task_id: str) -> bool:
        self.cancelled.append(task_id)
        return True


@pytest.mark.asyncio
async def test_interface_delegate_steer_report_and_dormant_notifications(tmp_path: Path) -> None:
    paths = WingmanPaths.from_home(tmp_path)
    paths.ensure_directories()
    mem = MemoryStore(paths)
    bb = BlackBoxLogger.from_paths(paths)
    bus = EventBus()
    session = Session(idle_unload_seconds=600)
    session.activate()

    notifications: list[tuple[str, str]] = []
    adapter = _FakeAgentAdapter()
    sup = AutopilotSupervisor(
        paths=paths,
        memory=mem,
        blackbox=bb,
        bus=bus,
        session=session,
        quiet_hours=QuietHoursConfig(enabled=False),
        adapters={"codex": adapter},
        notifier=lambda title, body: notifications.append((title, body)),
    )

    registry = HangarRegistry()
    registry.discover_directory(Path(__file__).resolve().parents[1] / "src" / "wingman" / "skills")
    registry.activate_skill("interface")
    executor = ActionExecutor(registry)
    ctx = ExecutionContext(
        session=session,
        paths=paths,
        memory=mem,
        blackbox=bb,
        keychain=KeychainStore(backend=InMemorySecretBackend()),
        accounts=AccountRegistry(),
        bus=bus,
        autopilot=sup,
    )

    try:
        # 1. Delegate asynchronously
        d_res = await executor.execute(
            "delegate_task",
            {"agent": "codex", "instruction": "Fix auth bug"},
            ctx,
            call_epoch=session.generation_epoch,
        )
        assert d_res.ok
        task_id = d_res.data["task_id"]
        assert session.active_task_id == task_id

        # 2. Steer existing task (updates same task_id rather than creating duplicate)
        s_res = await executor.execute(
            "steer_task",
            {"instruction": "Do not modify the database schema"},
            ctx,
            call_epoch=session.generation_epoch,
        )
        assert s_res.ok and s_res.data["task_id"] == task_id

        # Enter DORMANT while task finishes -> background completion should notify and queue briefing
        session.enter_dormant()
        record = await sup.wait_for_task(task_id, timeout=5.0)
        assert record["status"] == TaskState.COMPLETED.value
        assert len(sup.list_tasks()) == 1
        assert len(notifications) == 1
        assert len(sup.drain_briefings()) == 1

        # 3. Read off-context technical report on demand
        session.activate()
        r_res = await executor.execute(
            "read_task_report",
            {"task_id": task_id},
            ctx,
            call_epoch=session.generation_epoch,
        )
        assert r_res.ok and "Do not modify the database schema" in r_res.summary

        # Verify P4 events arrived on EventBus
        seen_types = set()
        while (ev := bus.get_nowait()) is not None:
            seen_types.add(ev.type)
        assert EventType.AGENT_TASK_STARTED in seen_types
        assert EventType.AGENT_TASK_COMPLETED in seen_types
    finally:
        await sup.shutdown()
        bb.close()


@pytest.mark.asyncio
async def test_autopilot_boot_reconciliation_quiet_hours_and_scheduler(tmp_path: Path) -> None:
    paths = WingmanPaths.from_home(tmp_path)
    paths.ensure_directories()
    mem = MemoryStore(paths)
    mem.save_tasks(
        {
            "tasks": {
                "wm-001": {"task_id": "wm-001", "agent": "codex", "status": "running"},
                "wm-002": {"task_id": "wm-002", "agent": "codex", "status": "completed"},
            }
        }
    )
    bb = BlackBoxLogger.from_paths(paths)
    bus = EventBus()
    session = Session()

    adapter = _FakeAgentAdapter()
    sup = AutopilotSupervisor(
        paths=paths,
        memory=mem,
        blackbox=bb,
        bus=bus,
        session=session,
        adapters={"codex": adapter},
    )
    try:
        reconciled = sup.reconcile_on_boot()
        assert reconciled == ["wm-001"]
        tasks = sup.list_tasks()
        assert tasks["wm-001"]["status"] == "interrupted"
        assert tasks["wm-002"]["status"] == "completed"

        # Quiet hours wrap-around check
        qh = QuietHoursConfig(enabled=True, start="22:30", end="07:30")
        assert is_within_quiet_hours(qh, datetime(2026, 12, 17, 23, 15)) is True
        assert is_within_quiet_hours(qh, datetime(2026, 12, 17, 14, 0)) is False

        # Scheduled job runs when due
        sup.add_job(
            AutopilotJob(
                job_id="daily-check",
                name="Check repo",
                agent="codex",
                instruction="Run smoke tests",
                interval_seconds=60,
                last_run_at=0.0,
            )
        )
        launched = await sup.run_due_jobs(now=1000.0)
        assert len(launched) == 1
        await sup.wait_for_task(launched[0], timeout=5.0)
    finally:
        await sup.shutdown()
        bb.close()
