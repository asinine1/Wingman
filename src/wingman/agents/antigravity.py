"""Antigravity Fleet adapter."""

from __future__ import annotations

from .adapter import AgentCapabilities, CliSubprocessAdapter, TaskSpec


class AntigravityAdapter(CliSubprocessAdapter):
    id = "antigravity"
    binary_name = "agy"
    capabilities = AgentCapabilities(
        supports_steer=True,
        supports_cancel=True,
        supports_stream=False,
        supports_resume=False,
    )

    def build_submit_args(self, binary: str, task: TaskSpec) -> list[str]:
        return [binary, "chat", "--prompt", task.full_prompt()]
