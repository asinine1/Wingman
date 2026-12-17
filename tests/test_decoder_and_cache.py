from dataclasses import dataclass

from wingman.inference.cache import InferenceState
from wingman.inference.compaction import ContextPressure, evaluate_context_pressure
from wingman.inference.decoder import OutputStreamParser


def test_stream_parser_splits_think_tool_calls_and_spoken_across_chunks() -> None:
    parser = OutputStreamParser(initial_in_think=True)
    chunks = [
        "Let me check ",
        "that.<",
        "/think>Opening ",
        "Classroom now.",
        "<tool_",
        "call>\n<function=open_url>\n",
        "<parameter=url>\nhttps://classroom.google.com\n</parameter>\n",
        "</function>\n</tool_call>",
        " Done!",
    ]

    spoken = []
    thinking = []
    tools = []
    for c in chunks:
        ev = parser.feed(c)
        spoken.append(ev.spoken_text)
        thinking.append(ev.thinking_text)
        tools.extend(ev.tool_calls)
    tail = parser.flush()
    spoken.append(tail.spoken_text)

    assert "".join(thinking) == "Let me check that."
    assert "".join(spoken) == "Opening Classroom now. Done!"
    assert tools == [{"name": "open_url", "arguments": {"url": "https://classroom.google.com"}}]


def test_stream_parser_holds_partial_tag_prefix() -> None:
    parser = OutputStreamParser(initial_in_think=False)
    e1 = parser.feed("Hello <tool")
    assert e1.spoken_text == "Hello "
    e2 = parser.feed("_call><function=stop></function></tool_call>")
    assert e2.spoken_text == ""
    assert e2.tool_calls == [{"name": "stop", "arguments": {}}]


@dataclass
class _FakeArraysCache:
    state: list[list[int]]


@dataclass
class _FakeRotatingKVCache:
    keys: list[int]
    values: list[int]
    offset: int
    _idx: int


class _FakeKVCache:
    def __init__(self, offset: int) -> None:
        self.offset = offset

    def trim(self, n: int) -> int:
        self.offset -= n
        return n


def test_hybrid_checkpoint_snapshot_and_restore() -> None:
    cache = [
        _FakeArraysCache(state=[[1, 2]]),
        _FakeRotatingKVCache(keys=[10, 11], values=[20, 21], offset=5, _idx=1),
        _FakeKVCache(offset=10),
    ]
    state = InferenceState(committed_tokens=list(range(10)))
    state.save_checkpoint(cache, "turn_start", epoch=1)

    # Mutate forward as if speculative tokens ran
    cache[0].state[0].append(99)
    cache[1].keys.append(12)
    cache[1].offset = 8
    cache[1]._idx = 2
    cache[2].offset = 13
    state.committed_tokens.extend([10, 11, 12])

    ckpt = state.restore_checkpoint(cache, "turn_start")
    assert ckpt.token_count == 10
    assert len(state.committed_tokens) == 10
    assert cache[0].state == [[1, 2]]
    assert cache[1].keys == [10, 11]
    assert cache[1].offset == 5
    assert cache[1]._idx == 1
    assert cache[2].offset == 10


def test_context_pressure_thresholds() -> None:
    assert evaluate_context_pressure(4000).pressure == ContextPressure.NORMAL
    assert evaluate_context_pressure(18000).pressure == ContextPressure.FILTER_ENV
    assert evaluate_context_pressure(25000).pressure == ContextPressure.PREPARE_COMPACT
    assert evaluate_context_pressure(29000).pressure == ContextPressure.MUST_COMPACT
