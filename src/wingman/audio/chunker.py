"""ActionableChunker: extracts complete low-risk speech clauses mid-utterance."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Conjunction/clause boundaries where a complete leading command can execute immediately.
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:[;!?]|\.(?=\s)|\band\s+then\b|\bthen\b|\band\b)\s*",
    re.IGNORECASE,
)

# Trailing incomplete function words indicate the user hasn't finished naming the target yet.
_INCOMPLETE_TRAILING_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "my",
        "of",
        "on",
        "or",
        "the",
        "their",
        "then",
        "this",
        "that",
        "to",
        "with",
        "your",
    }
)

# Only reversible, non-destructive, unambiguous tools may run before SPEECH_END.
SAFE_MID_UTTERANCE_TOOLS: frozenset[str] = frozenset(
    {
        "activate_skill",
        "open_app",
        "open_url",
        "browser_observe",
        "browser_navigate",
        "browser_scroll",
        "browser_tabs",
        "browser_switch_tab",
        "computer_observe",
        "computer_scroll",
        "computer_ocr",
        "start_scroll",
        "stop_scroll",
        "get_current_time",
        "memory_recall",
        "task_status",
    }
)


def is_safe_mid_utterance_tool(tool_name: str) -> bool:
    return tool_name in SAFE_MID_UTTERANCE_TOOLS


@dataclass(frozen=True, slots=True)
class ActionableChunk:
    text: str
    is_final: bool
    reason: str


class ActionableChunker:
    """Streams complete actionable clauses from growing stable transcripts."""

    def __init__(self, *, min_clause_words: int = 2, pause_threshold_ms: int = 260) -> None:
        self.min_clause_words = max(1, min_clause_words)
        self.pause_threshold_ms = pause_threshold_ms
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0

    def feed(
        self,
        stable_text: str,
        *,
        silence_ms: float = 0.0,
        is_final: bool = False,
    ) -> list[ActionableChunk]:
        chunks: list[ActionableChunk] = []
        if len(stable_text) < self._cursor:
            self._cursor = 0

        while True:
            rem = stable_text[self._cursor :]
            if not rem.strip():
                break

            match = _CLAUSE_SPLIT_RE.search(rem)
            if match is not None:
                head = rem[: match.start()].strip()
                words = head.split()
                if len(words) >= self.min_clause_words and not _ends_incomplete(words):
                    chunks.append(ActionableChunk(text=head, is_final=False, reason="clause_boundary"))
                    self._cursor += match.end()
                    continue
                # If head is empty (leading conjunction like "and ..."), skip past conjunction cleanly.
                if not head:
                    self._cursor += match.end()
                    continue
            break

        rem = stable_text[self._cursor :].strip()
        if not rem:
            return chunks

        if is_final:
            chunks.append(ActionableChunk(text=rem, is_final=True, reason="speech_end"))
            self._cursor = len(stable_text)
        elif silence_ms >= self.pause_threshold_ms:
            words = rem.split()
            if len(words) >= self.min_clause_words and not _ends_incomplete(words):
                chunks.append(ActionableChunk(text=rem, is_final=False, reason="micro_pause"))
                self._cursor = len(stable_text)

        return chunks


def _ends_incomplete(words: list[str]) -> bool:
    if not words:
        return True
    last = words[-1].lower().rstrip(".,!?;:")
    return last in _INCOMPLETE_TRAILING_WORDS
