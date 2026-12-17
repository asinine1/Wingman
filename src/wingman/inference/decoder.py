"""Incremental token-stream parser for LFM3 <think>, <tool_call>, and spoken output."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_FUNC_PATTERN = re.compile(r"<function=([^\n>]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_PATTERN = re.compile(
    r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>(?=\s*(?:<parameter=|\Z))",
    re.DOTALL,
)

_OPEN_TAGS = ("<think>", "<tool_call>")
_CLOSE_THINK = "</think>"
_CLOSE_TOOL = "</tool_call>"


def _coerce_param_value(raw: str) -> Any:
    stripped = raw.strip()
    if not stripped:
        return ""
    if stripped in ("true", "false", "null") or stripped[0] in ('{', '[', '"') or stripped.lstrip("-").isdigit():
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    return raw


def parse_tool_call_xml(block: str) -> dict[str, Any] | None:
    """Parse an LFM3 XML-inline `<tool_call>` body into `{name, arguments}`."""
    m = _FUNC_PATTERN.search(block)
    if not m:
        return None
    name = m.group(1).strip()
    body = m.group(2)
    args: dict[str, Any] = {}
    for pm in _PARAM_PATTERN.finditer(body):
        key = pm.group(1).strip()
        val = _coerce_param_value(pm.group(2))
        args[key] = val
    return {"name": name, "arguments": args}


@dataclass(slots=True)
class ParsedStreamEvents:
    spoken_text: str = ""
    thinking_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class OutputStreamParser:
    """Statefully splits streamed tokens into spoken text, thinking, and tool calls.

    Buffers potential partial XML open/close tags so incomplete `<tool_call>` or
    `<think>` prefixes never leak into TTS output before a tag resolves.
    """

    def __init__(self, initial_in_think: bool = False) -> None:
        self._buf = ""
        self._mode: str = "think" if initial_in_think else "text"

    def reset(self, initial_in_think: bool = False) -> None:
        self._buf = ""
        self._mode = "think" if initial_in_think else "text"

    def feed(self, chunk: str) -> ParsedStreamEvents:
        events = ParsedStreamEvents()
        if not chunk:
            return events
        self._buf += chunk

        while self._buf:
            if self._mode == "think":
                end_idx = self._buf.find(_CLOSE_THINK)
                if end_idx != -1:
                    events.thinking_text += self._buf[:end_idx]
                    self._buf = self._buf[end_idx + len(_CLOSE_THINK) :]
                    self._mode = "text"
                    continue
                safe, self._buf = self._split_safe_prefix(self._buf, (_CLOSE_THINK,))
                events.thinking_text += safe
                break

            if self._mode == "tool_call":
                end_idx = self._buf.find(_CLOSE_TOOL)
                if end_idx != -1:
                    raw_block = self._buf[:end_idx]
                    self._buf = self._buf[end_idx + len(_CLOSE_TOOL) :]
                    self._mode = "text"
                    parsed = parse_tool_call_xml(raw_block)
                    if parsed is not None:
                        events.tool_calls.append(parsed)
                    continue
                break

            # Normal text mode: look for earliest <think> or <tool_call>
            next_think = self._buf.find("<think>")
            next_tool = self._buf.find("<tool_call>")
            candidates = [(idx, tag) for idx, tag in ((next_think, "think"), (next_tool, "tool_call")) if idx != -1]
            if candidates:
                idx, next_mode = min(candidates, key=lambda x: x[0])
                if idx > 0:
                    events.spoken_text += self._buf[:idx]
                tag_len = len("<think>") if next_mode == "think" else len("<tool_call>")
                self._buf = self._buf[idx + tag_len :]
                self._mode = next_mode
                continue

            safe, self._buf = self._split_safe_prefix(self._buf, _OPEN_TAGS)
            events.spoken_text += safe
            break

        return events

    def flush(self) -> ParsedStreamEvents:
        """Flush trailing plain text at end-of-turn (drops incomplete XML tags)."""
        events = ParsedStreamEvents()
        if self._mode == "text" and self._buf:
            events.spoken_text = self._buf
        elif self._mode == "think" and self._buf:
            events.thinking_text = self._buf
        self._buf = ""
        self._mode = "text"
        return events

    @staticmethod
    def _split_safe_prefix(text: str, markers: tuple[str, ...]) -> tuple[str, str]:
        """Hold back any trailing substring that is a prefix of one of `markers`."""
        max_hold = 0
        for marker in markers:
            limit = min(len(text), len(marker) - 1)
            for k in range(1, limit + 1):
                if text.endswith(marker[:k]):
                    max_hold = max(max_hold, k)
        if max_hold == 0:
            return text, ""
        return text[:-max_hold], text[-max_hold:]
