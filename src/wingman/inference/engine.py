"""Single-owner MLX inference engine with token-boundary interruption and Strategy A/B injection."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from wingman.config import InferenceConfig

from .cache import InferenceState, ReasoningMode
from .compaction import build_compaction_prompt, evaluate_context_pressure
from .decoder import OutputStreamParser


@dataclass(slots=True)
class StreamDelta:
    token_id: int
    raw_piece: str
    spoken_delta: str = ""
    thinking_delta: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    epoch: int = 0


@dataclass(slots=True)
class GenerationOutcome:
    raw_text: str
    spoken_text: str
    thinking_text: str
    tool_calls: list[dict[str, Any]]
    tokens_generated: int
    interrupted: bool
    epoch: int
    prefill_ms: float
    decode_ms: float

    @property
    def decode_tps(self) -> float:
        if self.decode_ms <= 0 or self.tokens_generated <= 0:
            return 0.0
        return self.tokens_generated / (self.decode_ms / 1000.0)


class ModelBackend(Protocol):
    """Abstract model backend enabling both real MLX execution and fast unit-test fakes."""

    @property
    def eos_token_id(self) -> int: ...

    @property
    def active_memory_mb(self) -> float: ...

    @property
    def peak_memory_mb(self) -> float: ...

    def load(self) -> float: ...
    def unload(self) -> None: ...
    def make_cache(self) -> list[Any]: ...
    def encode(self, text: str) -> list[int]: ...
    def decode_token(self, token_id: int) -> str: ...
    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str: ...
    def prefill(self, cache: list[Any], token_ids: Sequence[int], chunk_size: int = 512) -> Any: ...
    def step(self, cache: list[Any], token_id: int) -> Any: ...
    def sample(self, logits: Any, temperature: float = 0.2) -> int: ...
    def clear_metal_cache(self) -> None: ...


def resolve_lfm3_model_path(configured: str) -> str:
    """Resolve model path cleanly across WINGMAN_MODEL_PATH, local paths, and oMLX cache."""
    env_override = os.environ.get("WINGMAN_MODEL_PATH")
    if env_override:
        return str(Path(env_override).expanduser())

    candidate = Path(configured).expanduser()
    if candidate.exists():
        return str(candidate)

    if configured == "LiquidAI/LFM3-1.7B":
        local_omlx = Path.home() / ".omlx" / "models" / "UraionLabs" / "LFM3-1.7B-MLX-oQ8e"
        if local_omlx.exists():
            return str(local_omlx)

    return configured


class Lfm3MlxBackend:
    """Direct MLX backend for LFM3 via mlx_vlm."""

    def __init__(self, model_path: str) -> None:
        self.configured_path = model_path
        self.resolved_path = resolve_lfm3_model_path(model_path)
        self._model: Any = None
        self._tokenizer: Any = None
        self._mx: Any = None

    @property
    def eos_token_id(self) -> int:
        assert self._tokenizer is not None
        return int(self._tokenizer.eos_token_id)

    @property
    def active_memory_mb(self) -> float:
        if self._mx is None:
            return 0.0
        return float(self._mx.get_active_memory()) / 1e6

    @property
    def peak_memory_mb(self) -> float:
        if self._mx is None:
            return 0.0
        return float(self._mx.get_peak_memory()) / 1e6

    def load(self) -> float:
        import mlx.core as mx  # type: ignore[import-not-found]
        from mlx_vlm import load  # type: ignore[import-not-found]

        self._mx = mx
        t0 = time.perf_counter()
        model, processor = load(self.resolved_path)
        mx.eval(model.parameters())
        self._model = model
        self._tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        return (time.perf_counter() - t0) * 1000.0

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        if self._mx is not None:
            self._mx.clear_cache()

    def make_cache(self) -> list[Any]:
        assert self._model is not None
        return self._model.make_cache()

    def encode(self, text: str) -> list[int]:
        assert self._tokenizer is not None
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def decode_token(self, token_id: int) -> str:
        assert self._tokenizer is not None
        return str(self._tokenizer.decode([token_id], skip_special_tokens=False))

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert self._tokenizer is not None
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
            "enable_thinking": enable_thinking,
        }
        if tools:
            kwargs["tools"] = tools
        return str(self._tokenizer.apply_chat_template(messages, **kwargs))

    def prefill(self, cache: list[Any], token_ids: Sequence[int], chunk_size: int = 512) -> Any:
        assert self._model is not None and self._mx is not None
        mx = self._mx
        logits = None
        ids = list(token_ids)
        for i in range(0, len(ids), chunk_size):
            chunk = mx.array([ids[i : i + chunk_size]])
            out = self._model(chunk, cache=cache)
            logits = out.logits[:, -1, :]
            mx.eval(logits)
        return logits

    def step(self, cache: list[Any], token_id: int) -> Any:
        assert self._model is not None and self._mx is not None
        mx = self._mx
        out = self._model(mx.array([[token_id]]), cache=cache)
        logits = out.logits[:, -1, :]
        mx.eval(logits)
        return logits

    def sample(self, logits: Any, temperature: float = 0.2) -> int:
        assert self._mx is not None
        mx = self._mx
        row = logits[0]
        if temperature <= 0.0:
            return int(mx.argmax(row).item())
        scaled = row / temperature
        return int(mx.random.categorical(scaled).item())

    def clear_metal_cache(self) -> None:
        if self._mx is not None:
            self._mx.clear_cache()


class InferenceEngine:
    """Single-owner MLX inference engine supporting token-boundary preemption."""

    def __init__(
        self,
        config: InferenceConfig,
        *,
        backend: ModelBackend | None = None,
    ) -> None:
        self.config = config
        self.backend: ModelBackend = backend or Lfm3MlxBackend(config.model_path)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wingman-mlx")
        self._interrupt_flag = threading.Event()
        self._loaded = False
        self._cache: list[Any] = []
        self._logits: Any = None
        self.state = InferenceState()
        self._system_prompt = ""
        self._tools: list[dict[str, Any]] = []
        self._transcript_history: list[tuple[str, str]] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def request_interrupt(self) -> None:
        """Signal the active decoding loop to suspend at the next token boundary."""
        self._interrupt_flag.set()

    def clear_interrupt(self) -> None:
        self._interrupt_flag.clear()

    async def warmup(self, system_prompt: str, tools: list[dict[str, Any]] | None = None) -> dict[str, float]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._warmup_sync, system_prompt, tools or [])

    async def unload(self) -> None:
        self._interrupt_flag.set()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._unload_sync)

    async def generate_user_turn(
        self,
        text: str,
        *,
        mode: ReasoningMode = "DIRECT",
        epoch: int = 0,
        on_delta: Callable[[StreamDelta], None] | None = None,
        max_tokens: int | None = None,
    ) -> GenerationOutcome:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self._generate_user_turn_sync,
            text,
            mode,
            epoch,
            on_delta,
            max_tokens or self.config.max_generation_tokens,
        )

    async def inject_event_and_generate(
        self,
        event_tag: str,
        text: str,
        *,
        mode: ReasoningMode = "DIRECT",
        epoch: int = 0,
        prior_spoken_prefix: str = "",
        on_delta: Callable[[StreamDelta], None] | None = None,
        max_tokens: int | None = None,
    ) -> GenerationOutcome:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self._inject_event_and_generate_sync,
            event_tag,
            text,
            mode,
            epoch,
            prior_spoken_prefix,
            on_delta,
            max_tokens or self.config.max_generation_tokens,
        )

    async def inject_tool_result_and_generate(
        self,
        result_payload: dict[str, Any] | str,
        *,
        additional_tools: list[dict[str, Any]] | None = None,
        mode: ReasoningMode = "DIRECT",
        epoch: int = 0,
        on_delta: Callable[[StreamDelta], None] | None = None,
        max_tokens: int | None = None,
    ) -> GenerationOutcome:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self._inject_tool_result_and_generate_sync,
            result_payload,
            additional_tools,
            mode,
            epoch,
            on_delta,
            max_tokens or self.config.max_generation_tokens,
        )

    async def compact_context(self, active_constraints: list[str] | None = None) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._compact_sync, active_constraints or [])

    def close(self) -> None:
        self._interrupt_flag.set()
        self._executor.shutdown(wait=False)

    # --- Single-owner synchronous worker methods ---

    def _warmup_sync(self, system_prompt: str, tools: list[dict[str, Any]]) -> dict[str, float]:
        load_ms = self.backend.load() if not self._loaded else 0.0
        self._loaded = True
        self._system_prompt = system_prompt
        self._tools = tools

        # Pre-compile short-batch shapes (1, 16, 64) to avoid cold Metal compile latency on first interrupt.
        t_warm0 = time.perf_counter()
        dummy_cache = self.backend.make_cache()
        for batch_n in self.config.warmup_batch_sizes:
            dummy_ids = [1] * max(1, batch_n)
            _ = self.backend.prefill(dummy_cache, dummy_ids)
        del dummy_cache
        self.backend.clear_metal_cache()
        shape_warmup_ms = (time.perf_counter() - t_warm0) * 1000.0

        # Prefill base system prompt + Hangar index and anchor `base_system` checkpoint.
        t_sys0 = time.perf_counter()
        self._cache = self.backend.make_cache()
        self.state = InferenceState()
        base_str = self.backend.format_chat(
            [{"role": "system", "content": system_prompt}],
            tools=tools if tools else None,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        base_ids = self.backend.encode(base_str)
        self._logits = self.backend.prefill(self._cache, base_ids)
        self.state.committed_tokens.extend(base_ids)
        self.state.save_checkpoint(self._cache, "base_system", epoch=0)
        self.state.save_checkpoint(self._cache, "turn_start", epoch=0)
        base_prefill_ms = (time.perf_counter() - t_sys0) * 1000.0

        return {
            "load_ms": load_ms,
            "shape_warmup_ms": shape_warmup_ms,
            "base_prefill_ms": base_prefill_ms,
            "base_tokens": float(len(base_ids)),
            "active_memory_mb": self.backend.active_memory_mb,
        }

    def _unload_sync(self) -> None:
        self._cache = []
        self._logits = None
        self.state = InferenceState()
        self.backend.unload()
        self._loaded = False

    def _generate_user_turn_sync(
        self,
        text: str,
        mode: ReasoningMode,
        epoch: int,
        on_delta: Callable[[StreamDelta], None] | None,
        max_tokens: int,
    ) -> GenerationOutcome:
        if not self._loaded:
            raise RuntimeError("InferenceEngine must be warmed up before generating.")

        self.clear_interrupt()
        self.state.reasoning_mode = mode
        self.state.save_checkpoint(self._cache, "turn_start", epoch=epoch)

        think_open = "<think>" if mode == "THINK" else "<think></think>"
        turn_str = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n{think_open}"
        turn_ids = self.backend.encode(turn_str)

        t_pre0 = time.perf_counter()
        self._logits = self.backend.prefill(self._cache, turn_ids)
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
        self.state.committed_tokens.extend(turn_ids)
        self._transcript_history.append(("user", text))

        outcome = self._decode_loop_sync(
            initial_in_think=(mode == "THINK"),
            epoch=epoch,
            prefill_ms=prefill_ms,
            on_delta=on_delta,
            max_tokens=max_tokens,
        )
        if not outcome.interrupted:
            self._close_assistant_turn_sync()
        self._transcript_history.append(("assistant", outcome.spoken_text or outcome.raw_text))
        return outcome

    def _inject_event_and_generate_sync(
        self,
        event_tag: str,
        text: str,
        mode: ReasoningMode,
        epoch: int,
        prior_spoken_prefix: str,
        on_delta: Callable[[StreamDelta], None] | None,
        max_tokens: int,
    ) -> GenerationOutcome:
        if not self._loaded:
            raise RuntimeError("InferenceEngine must be warmed up before injecting events.")

        self.clear_interrupt()
        self.state.reasoning_mode = mode
        think_open = "<think>" if mode == "THINK" else "<think></think>"

        if self.config.injection_strategy == "strategy_b" and "turn_start" in self.state.checkpoints:
            self.state.restore_checkpoint(self._cache, "turn_start")
            prefix_note = f"(Interrupted partial reply: {prior_spoken_prefix!r})" if prior_spoken_prefix else ""
            inj_str = (
                f"{prefix_note}\n"
                f"<|im_start|>user\n[EVENT: {event_tag}] {text}<|im_end|>\n"
                f"<|im_start|>assistant\n{think_open}"
            )
        else:
            # Strategy A: Turn-delimited mid-generation event injection preserving full cache.
            inj_str = (
                f"<|im_end|>\n"
                f"<|im_start|>user\n[EVENT: {event_tag}] {text}<|im_end|>\n"
                f"<|im_start|>assistant\n{think_open}"
            )

        inj_ids = self.backend.encode(inj_str)
        t_pre0 = time.perf_counter()
        self._logits = self.backend.prefill(self._cache, inj_ids)
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
        self.state.committed_tokens.extend(inj_ids)
        self._transcript_history.append(("user", f"[{event_tag}] {text}"))

        outcome = self._decode_loop_sync(
            initial_in_think=(mode == "THINK"),
            epoch=epoch,
            prefill_ms=prefill_ms,
            on_delta=on_delta,
            max_tokens=max_tokens,
        )
        if not outcome.interrupted:
            self._close_assistant_turn_sync()
        self._transcript_history.append(("assistant", outcome.spoken_text or outcome.raw_text))
        return outcome

    def _inject_tool_result_and_generate_sync(
        self,
        result_payload: dict[str, Any] | str,
        additional_tools: list[dict[str, Any]] | None,
        mode: ReasoningMode,
        epoch: int,
        on_delta: Callable[[StreamDelta], None] | None,
        max_tokens: int,
    ) -> GenerationOutcome:
        self.clear_interrupt()
        self.state.reasoning_mode = mode
        think_open = "<think>" if mode == "THINK" else "<think></think>"

        body = result_payload if isinstance(result_payload, str) else json.dumps(result_payload, ensure_ascii=False)
        extra_block = ""
        if additional_tools:
            lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in additional_tools)
            extra_block = f"\n<additional_tools>\n{lines}\n</additional_tools>"

        tool_str = (
            f"<|im_start|>tool\n"
            f"<tool_response>\n{body}{extra_block}\n</tool_response><|im_end|>\n"
            f"<|im_start|>assistant\n{think_open}"
        )
        tool_ids = self.backend.encode(tool_str)
        t_pre0 = time.perf_counter()
        self._logits = self.backend.prefill(self._cache, tool_ids)
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
        self.state.committed_tokens.extend(tool_ids)

        outcome = self._decode_loop_sync(
            initial_in_think=(mode == "THINK"),
            epoch=epoch,
            prefill_ms=prefill_ms,
            on_delta=on_delta,
            max_tokens=max_tokens,
        )
        if not outcome.interrupted:
            self._close_assistant_turn_sync()
        return outcome

    def _decode_loop_sync(
        self,
        *,
        initial_in_think: bool,
        epoch: int,
        prefill_ms: float,
        on_delta: Callable[[StreamDelta], None] | None,
        max_tokens: int,
    ) -> GenerationOutcome:
        parser = OutputStreamParser(initial_in_think=initial_in_think)
        eos_id = self.backend.eos_token_id

        raw_pieces: list[str] = []
        spoken_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tokens_generated = 0
        interrupted = False

        t_dec0 = time.perf_counter()
        for _ in range(max_tokens):
            if self._interrupt_flag.is_set():
                interrupted = True
                break

            tok = self.backend.sample(self._logits, temperature=self.config.temperature)
            if tok == eos_id:
                break

            tokens_generated += 1
            self.state.committed_tokens.append(tok)
            piece = self.backend.decode_token(tok)
            raw_pieces.append(piece)

            parsed = parser.feed(piece)
            if parsed.spoken_text:
                spoken_parts.append(parsed.spoken_text)
            if parsed.thinking_text:
                thinking_parts.append(parsed.thinking_text)
            if parsed.tool_calls:
                tool_calls.extend(parsed.tool_calls)

            if on_delta is not None:
                on_delta(
                    StreamDelta(
                        token_id=tok,
                        raw_piece=piece,
                        spoken_delta=parsed.spoken_text,
                        thinking_delta=parsed.thinking_text,
                        tool_calls=list(parsed.tool_calls),
                        epoch=epoch,
                    )
                )

            if self._interrupt_flag.is_set():
                interrupted = True
                break

            self._logits = self.backend.step(self._cache, tok)

        if not interrupted:
            tail = parser.flush()
            if tail.spoken_text:
                spoken_parts.append(tail.spoken_text)
            if tail.thinking_text:
                thinking_parts.append(tail.thinking_text)
            if on_delta is not None and (tail.spoken_text or tail.thinking_text):
                on_delta(
                    StreamDelta(
                        token_id=-1,
                        raw_piece="",
                        spoken_delta=tail.spoken_text,
                        thinking_delta=tail.thinking_text,
                        epoch=epoch,
                    )
                )

        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        spoken_text = "".join(spoken_parts).strip()
        self.state.last_turn_spoken_prefix = spoken_text
        return GenerationOutcome(
            raw_text="".join(raw_pieces),
            spoken_text=spoken_text,
            thinking_text="".join(thinking_parts).strip(),
            tool_calls=tool_calls,
            tokens_generated=tokens_generated,
            interrupted=interrupted,
            epoch=epoch,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
        )

    def _close_assistant_turn_sync(self) -> None:
        end_ids = self.backend.encode("<|im_end|>\n")
        if end_ids:
            self._logits = self.backend.prefill(self._cache, end_ids)
            self.state.committed_tokens.extend(end_ids)

    def _compact_sync(self, active_constraints: list[str]) -> dict[str, Any]:
        if not self._loaded or "base_system" not in self.state.checkpoints:
            raise RuntimeError("Cannot compact before base_system checkpoint exists.")

        before_tokens = self.state.context_tokens
        recent_turns = self._transcript_history[-12:]
        excerpt = "\n".join(f"{role.upper()}: {msg}" for role, msg in recent_turns)
        prompt = build_compaction_prompt(excerpt, active_constraints=active_constraints)

        # Generate summary using current live state before resetting cache
        summary_outcome = self._generate_user_turn_sync(
            prompt,
            mode="DIRECT",
            epoch=0,
            on_delta=None,
            max_tokens=450,
        )
        summary_text = summary_outcome.spoken_text or excerpt[-1200:]

        # Restore base_system checkpoint and prefill compacted summary + last 2 verbatim turns
        self.state.restore_checkpoint(self._cache, "base_system")
        tail_turns = self._transcript_history[-4:]
        tail_block = "\n".join(f"{r.upper()}: {m}" for r, m in tail_turns if not m.startswith("Summarize the active"))
        compact_msg = (
            f"<|im_start|>user\n[SESSION_MEMORY_SUMMARY]\n{summary_text}\n"
            f"[RECENT_TURNS]\n{tail_block}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>Understood, continuing with full context.<|im_end|>\n"
        )
        compact_ids = self.backend.encode(compact_msg)
        self._logits = self.backend.prefill(self._cache, compact_ids)
        self.state.committed_tokens.extend(compact_ids)
        self.state.save_checkpoint(self._cache, "turn_start", epoch=0)
        self.state.compaction_count += 1
        self.backend.clear_metal_cache()

        pressure = evaluate_context_pressure(
            self.state.context_tokens,
            max_tokens=self.config.max_context_tokens,
            trigger_tokens=self.config.compaction_trigger_tokens,
        )
        return {
            "before_tokens": before_tokens,
            "after_tokens": self.state.context_tokens,
            "compaction_count": self.state.compaction_count,
            "pressure": pressure.pressure.value,
        }
