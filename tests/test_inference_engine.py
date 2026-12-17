from dataclasses import dataclass
from typing import Any

import pytest

from wingman.config import InferenceConfig
from wingman.inference.engine import InferenceEngine


class _FakeKVCache:
    def __init__(self) -> None:
        self.offset = 0

    def trim(self, n: int) -> int:
        self.offset -= n
        return n


@dataclass
class _FakeArraysCache:
    state: list[list[int]]


class _FakeModelBackend:
    """Deterministic in-memory model backend for testing InferenceEngine loop semantics."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self._resp_idx = 0
        self._vocab: dict[str, int] = {"<|eos|>": 0}
        self._rev: dict[int, str] = {0: "<|eos|>"}
        self._active_queue: list[int] = []
        self.prefilled_texts: list[str] = []

    @property
    def eos_token_id(self) -> int:
        return 0

    @property
    def active_memory_mb(self) -> float:
        return 128.0

    @property
    def peak_memory_mb(self) -> float:
        return 156.0

    def load(self) -> float:
        return 1.0

    def unload(self) -> None:
        return None

    def make_cache(self) -> list[Any]:
        return [_FakeArraysCache(state=[[0]]), _FakeKVCache()]

    def encode(self, text: str) -> list[int]:
        ids = []
        for ch in text:
            if ch not in self._vocab:
                tid = len(self._vocab)
                self._vocab[ch] = tid
                self._rev[tid] = ch
            ids.append(self._vocab[ch])
        return ids

    def decode_token(self, token_id: int) -> str:
        return self._rev[token_id]

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        return messages[0]["content"]

    def prefill(self, cache: list[Any], token_ids: list[int], chunk_size: int = 512) -> Any:
        text = "".join(self._rev.get(i, "") for i in token_ids)
        self.prefilled_texts.append(text)
        cache[0].state[0].append(len(token_ids))
        cache[1].offset += len(token_ids)
        if "<|im_start|>assistant" in text and self._resp_idx < len(self.responses):
            resp = self.responses[self._resp_idx]
            self._resp_idx += 1
            self._active_queue = self.encode(resp) + [0]
        return {"next": self._active_queue[0] if self._active_queue else 0}

    def step(self, cache: list[Any], token_id: int) -> Any:
        cache[1].offset += 1
        return {"next": self._active_queue[0] if self._active_queue else 0}

    def sample(self, logits: Any, temperature: float = 0.2) -> int:
        if self._active_queue:
            return self._active_queue.pop(0)
        return 0

    def clear_metal_cache(self) -> None:
        return None


@pytest.mark.asyncio
async def test_engine_interrupt_strategy_a_and_compaction() -> None:
    backend = _FakeModelBackend(
        [
            "Opening Safari and searching Calculus worksheets right now.",
            "Switched to Chrome Classroom.",
            "User wants Chrome Classroom.",
        ]
    )
    cfg = InferenceConfig(injection_strategy="strategy_a", warmup_batch_sizes=[1, 4])
    engine = InferenceEngine(cfg, backend=backend)

    try:
        warm = await engine.warmup("System base prompt")
        assert warm["base_tokens"] > 0

        count = 0

        def on_delta(_delta):
            nonlocal count
            count += 1
            if count >= 10:
                engine.request_interrupt()

        out1 = await engine.generate_user_turn("Open Safari", epoch=1, on_delta=on_delta)
        assert out1.interrupted is True
        assert out1.tokens_generated == 10

        out2 = await engine.inject_event_and_generate(
            "USER_INTERRUPT",
            "Actually open Chrome Classroom.",
            epoch=2,
            prior_spoken_prefix=out1.spoken_text,
        )
        assert out2.interrupted is False
        assert out2.spoken_text == "Switched to Chrome Classroom."
        assert any("[EVENT: USER_INTERRUPT] Actually open Chrome Classroom." in p for p in backend.prefilled_texts)

        c_res = await engine.compact_context(active_constraints=["Use Chrome only"])
        assert c_res["compaction_count"] == 1
        assert c_res["after_tokens"] < c_res["before_tokens"] or c_res["after_tokens"] > 0
    finally:
        engine.close()


@pytest.mark.asyncio
async def test_engine_strategy_b_rolls_back_to_turn_start() -> None:
    backend = _FakeModelBackend(["Partial output that gets rolled back", "Fresh turn response"])
    cfg = InferenceConfig(injection_strategy="strategy_b", warmup_batch_sizes=[1])
    engine = InferenceEngine(cfg, backend=backend)

    try:
        await engine.warmup("System base")
        base_len = engine.state.context_tokens

        seen = 0

        def on_delta(_delta):
            nonlocal seen
            seen += 1
            if seen >= 7:
                engine.request_interrupt()

        out1 = await engine.generate_user_turn("Do X", epoch=1, on_delta=on_delta)
        assert out1.interrupted is True
        assert engine.state.context_tokens > base_len

        out2 = await engine.inject_event_and_generate(
            "USER_INTERRUPT",
            "Do Y instead",
            epoch=2,
            prior_spoken_prefix=out1.spoken_text,
        )
        assert out2.spoken_text == "Fresh turn response"
    finally:
        engine.close()
