"""Codex CLI Fleet adapter."""

from __future__ import annotations

from .adapter import AgentCapabilities, CliSubprocessAdapter, TaskSpec


class CodexAdapter(CliSubprocessAdapter):
    id = "codex"
    binary_name = "codex"
    capabilities = AgentCapabilities(
        supports_steer=True,
        supports_cancel=True,
        supports_stream=False,
        supports_resume=True,
    )

    def build_submit_args(self, binary: str, task: TaskSpec) -> list[str]:
        return [binary, "exec", task.full_prompt()]

    def build_steer_args(
        self,
        binary: str,
        task: TaskSpec,
        instruction: str,
        session_id: str | None,
    ) -> list[str]:
        if session_id:
            return [binary, "exec", "resume", session_id, instruction]
        return self.build_submit_args(binary, task)
