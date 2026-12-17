"""Claude Code Fleet adapter."""

from __future__ import annotations

import json

from .adapter import AgentCapabilities, CliSubprocessAdapter, TaskSpec


class ClaudeCodeAdapter(CliSubprocessAdapter):
    id = "claude"
    binary_name = "claude"
    capabilities = AgentCapabilities(
        supports_steer=True,
        supports_cancel=True,
        supports_stream=False,
        supports_resume=True,
    )

    def build_submit_args(self, binary: str, task: TaskSpec) -> list[str]:
        return [binary, "-p", task.full_prompt(), "--output-format", "json"]

    def build_steer_args(
        self,
        binary: str,
        task: TaskSpec,
        instruction: str,
        session_id: str | None,
    ) -> list[str]:
        if session_id:
            return [binary, "-p", instruction, "--resume", session_id, "--output-format", "json"]
        return self.build_submit_args(binary, task)

    def parse_output(
        self,
        task: TaskSpec,
        stdout: str,
        stderr: str,
        returncode: int,
    ) -> tuple[str, str | None, str]:
        text = stdout.strip()
        if text.startswith("{"):
            try:
                payload = json.loads(text)
                result_text = str(payload.get("result", "")).strip() or text
                session_id = payload.get("session_id")
                first_line = result_text.splitlines()[0][:240]
                return first_line, str(session_id) if session_id else None, result_text
            except json.JSONDecodeError:
                pass
        return super().parse_output(task, stdout, stderr, returncode)
