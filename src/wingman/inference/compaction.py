"""32K context budget enforcement and checkpoint-based compaction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ContextPressure(StrEnum):
    NORMAL = "NORMAL"  # < 16K
    FILTER_ENV = "FILTER_ENV"  # 16K - 24K
    PREPARE_COMPACT = "PREPARE_COMPACT"  # 24K - 28K
    MUST_COMPACT = "MUST_COMPACT"  # >= 28K (hard ceiling 32K)


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    pressure: ContextPressure
    current_tokens: int
    max_tokens: int
    should_filter_env: bool
    should_compact: bool


def evaluate_context_pressure(
    current_tokens: int,
    *,
    max_tokens: int = 32768,
    trigger_tokens: int = 28000,
) -> CompactionPlan:
    if current_tokens >= trigger_tokens or current_tokens >= max_tokens:
        pressure = ContextPressure.MUST_COMPACT
    elif current_tokens >= 24000:
        pressure = ContextPressure.PREPARE_COMPACT
    elif current_tokens >= 16000:
        pressure = ContextPressure.FILTER_ENV
    else:
        pressure = ContextPressure.NORMAL

    return CompactionPlan(
        pressure=pressure,
        current_tokens=current_tokens,
        max_tokens=max_tokens,
        should_filter_env=pressure != ContextPressure.NORMAL,
        should_compact=pressure == ContextPressure.MUST_COMPACT,
    )


COMPACTION_SYSTEM_INSTRUCTION = (
    "Summarize the active session concisely for continuation. "
    "Preserve: (1) unresolved user objectives, (2) explicit constraints and corrections, "
    "(3) active delegated task IDs and workspaces, and (4) key environment state. "
    "Do not invent facts or drop active constraints."
)


def build_compaction_prompt(recent_transcript: str, active_constraints: list[str] | None = None) -> str:
    constraints_block = ""
    if active_constraints:
        joined = "\n".join(f"- {c}" for c in active_constraints)
        constraints_block = f"\nActive constraints to preserve verbatim:\n{joined}\n"
    return (
        f"{COMPACTION_SYSTEM_INSTRUCTION}\n"
        f"{constraints_block}\n"
        f"Conversation excerpt:\n{recent_transcript}\n\n"
        "Return a compact structured summary under 800 words."
    )
