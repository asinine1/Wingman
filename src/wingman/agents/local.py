"""Optional OpenAI-compatible Fleet endpoint adapter (user-configured)."""

from __future__ import annotations

from pathlib import Path

import httpx

from wingman.memory.store import atomic_write_text

from .adapter import AgentCapabilities, NormalizedAgentResult, TaskSpec, TaskState


class OpenAICompatibleAdapter:
    """Optional remote or heavy-local HTTP chat-completions adapter in Fleet."""

    id = "custom_llm"
    capabilities = AgentCapabilities(
        supports_steer=True,
        supports_cancel=True,
        supports_stream=False,
        supports_resume=False,
    )

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "default",
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    def is_available(self) -> bool:
        return bool(self.base_url)

    async def submit(self, task: TaskSpec, workspace_dir: Path) -> NormalizedAgentResult:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": task.full_prompt()}],
                },
            )
            resp.raise_for_status()
            data = resp.json()
        content = data["choices"][0]["message"]["content"]
        report_path = workspace_dir / "report.md"
        atomic_write_text(report_path, content + "\n")
        return NormalizedAgentResult(
            agent=self.id,
            task_id=task.task_id,
            status=TaskState.COMPLETED,
            summary=content.splitlines()[0][:240],
            report_path=str(report_path),
        )

    async def steer(self, task: TaskSpec, instruction: str, workspace_dir: Path) -> NormalizedAgentResult:
        if instruction not in task.constraints:
            task.constraints.append(instruction)
        return await self.submit(task, workspace_dir)

    async def cancel(self, task_id: str) -> bool:
        return False
