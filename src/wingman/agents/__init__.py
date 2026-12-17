"""Fleet external agent adapters."""

from .adapter import (
    AgentAdapter,
    AgentCapabilities,
    CliSubprocessAdapter,
    NormalizedAgentResult,
    TaskArtifactStore,
    TaskSpec,
    TaskState,
)
from .antigravity import AntigravityAdapter
from .claude import ClaudeCodeAdapter
from .codex import CodexAdapter
from .local import OpenAICompatibleAdapter

__all__ = [
    "AgentAdapter",
    "AgentCapabilities",
    "AntigravityAdapter",
    "ClaudeCodeAdapter",
    "CliSubprocessAdapter",
    "CodexAdapter",
    "NormalizedAgentResult",
    "OpenAICompatibleAdapter",
    "TaskArtifactStore",
    "TaskSpec",
    "TaskState",
]
