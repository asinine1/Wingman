"""Fleet AgentAdapter protocol, task persistence, and shared subprocess runner."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from wingman.config import WingmanPaths
from wingman.memory.store import atomic_write_text


class TaskState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, slots=True)
class AgentCapabilities:
    supports_steer: bool = True
    supports_cancel: bool = True
    supports_stream: bool = False
    supports_resume: bool = True


@dataclass(slots=True)
class TaskSpec:
    task_id: str
    agent: str
    instruction: str
    workspace: str | None = None
    constraints: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def full_prompt(self) -> str:
        if not self.constraints:
            return self.instruction
        joined = "\n".join(f"- {c}" for c in self.constraints)
        return f"{self.instruction}\n\nConstraints:\n{joined}"


@dataclass(slots=True)
class NormalizedAgentResult:
    agent: str
    task_id: str
    status: TaskState
    summary: str
    files_changed: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    warnings: list[str] = field(default_factory=list)
    report_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


class AgentAdapter(Protocol):
    id: str
    capabilities: AgentCapabilities

    def is_available(self) -> bool: ...
    async def submit(self, task: TaskSpec, workspace_dir: Path) -> NormalizedAgentResult: ...
    async def steer(self, task: TaskSpec, instruction: str, workspace_dir: Path) -> NormalizedAgentResult: ...
    async def cancel(self, task_id: str) -> bool: ...


class TaskArtifactStore:
    """Manages off-context task artifacts in $WINGMAN_HOME/tasks/<task_id>/."""

    def __init__(self, paths: WingmanPaths) -> None:
        self.paths = paths
        self.paths.ensure_directories()

    def task_dir(self, task_id: str) -> Path:
        d = self.paths.tasks_dir / task_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "artifacts").mkdir(exist_ok=True)
        return d

    def write_metadata(self, task_id: str, data: dict[str, Any]) -> None:
        atomic_write_text(self.task_dir(task_id) / "metadata.json", json.dumps(data, indent=2) + "\n")

    def write_instructions(self, task_id: str, spec: TaskSpec) -> None:
        atomic_write_text(self.task_dir(task_id) / "instructions.md", spec.full_prompt() + "\n")

    def append_event(self, task_id: str, event: dict[str, Any]) -> None:
        path = self.task_dir(task_id) / "events.jsonl"
        line = json.dumps({"ts": time.time(), **event}, ensure_ascii=False) + "\n"
        with path.open("a", encoding="utf-8") as f:
            f.write(line)

    def write_report(self, task_id: str, content: str) -> Path:
        path = self.task_dir(task_id) / "report.md"
        atomic_write_text(path, content)
        return path

    def read_report(self, task_id: str) -> str:
        path = self.paths.tasks_dir / task_id / "report.md"
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")


class CliSubprocessAdapter:
    """Reusable subprocess adapter for external coding-agent CLIs."""

    id: str = "cli"
    binary_name: str = ""
    capabilities = AgentCapabilities(
        supports_steer=True,
        supports_cancel=True,
        supports_stream=False,
        supports_resume=True,
    )

    def __init__(self, binary_path: str | None = None) -> None:
        self._explicit_binary = binary_path
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._session_ids: dict[str, str] = {}

    def resolve_binary(self) -> str | None:
        if self._explicit_binary:
            return self._explicit_binary
        return shutil.which(self.binary_name)

    def is_available(self) -> bool:
        return self.resolve_binary() is not None

    def build_submit_args(self, binary: str, task: TaskSpec) -> list[str]:
        raise NotImplementedError

    def build_steer_args(self, binary: str, task: TaskSpec, instruction: str, session_id: str | None) -> list[str]:
        return self.build_submit_args(binary, task)

    def parse_output(self, task: TaskSpec, stdout: str, stderr: str, returncode: int) -> tuple[str, str | None, str]:
        """Return `(compact_summary, external_session_id, full_report)`."""
        combined = stdout.strip() or stderr.strip() or f"(exit {returncode})"
        first_line = combined.splitlines()[0][:240]
        return first_line, None, combined

    async def submit(self, task: TaskSpec, workspace_dir: Path) -> NormalizedAgentResult:
        binary = self.resolve_binary()
        if not binary:
            return NormalizedAgentResult(
                agent=self.id,
                task_id=task.task_id,
                status=TaskState.FAILED,
                summary=f"{self.id} CLI ({self.binary_name}) is not installed on PATH.",
                warnings=["ADAPTER_UNAVAILABLE"],
            )
        return await self._run_cli(task, self.build_submit_args(binary, task), workspace_dir)

    async def steer(self, task: TaskSpec, instruction: str, workspace_dir: Path) -> NormalizedAgentResult:
        binary = self.resolve_binary()
        if not binary:
            return NormalizedAgentResult(
                agent=self.id,
                task_id=task.task_id,
                status=TaskState.FAILED,
                summary=f"{self.id} CLI ({self.binary_name}) is not installed on PATH.",
                warnings=["ADAPTER_UNAVAILABLE"],
            )
        await self.cancel(task.task_id)
        if instruction not in task.constraints:
            task.constraints.append(instruction)
        ext_session = self._session_ids.get(task.task_id)
        args = self.build_steer_args(binary, task, instruction, ext_session)
        return await self._run_cli(task, args, workspace_dir)

    async def cancel(self, task_id: str) -> bool:
        proc = self._procs.pop(task_id, None)
        if proc is None or proc.returncode is not None:
            return False
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            proc.kill()
            with contextlib.suppress(ProcessLookupError):
                await proc.wait()
        return True

    async def _run_cli(self, task: TaskSpec, cmd: list[str], workspace_dir: Path) -> NormalizedAgentResult:
        cwd = task.workspace or str(Path.cwd())
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._procs[task.task_id] = proc
        try:
            stdout_b, stderr_b = await proc.communicate()
        finally:
            self._procs.pop(task.task_id, None)

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        summary, ext_session, full_report = self.parse_output(task, stdout, stderr, proc.returncode or 0)
        if ext_session:
            self._session_ids[task.task_id] = ext_session

        report_path = workspace_dir / "report.md"
        atomic_write_text(report_path, full_report + "\n")

        status = TaskState.COMPLETED if proc.returncode == 0 else TaskState.FAILED
        warnings = [] if proc.returncode == 0 else [f"EXIT_{proc.returncode}"]
        return NormalizedAgentResult(
            agent=self.id,
            task_id=task.task_id,
            status=status,
            summary=summary,
            warnings=warnings,
            report_path=str(report_path),
        )
