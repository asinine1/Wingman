"""Streaming / chunked Parakeet STT with stable-prefix commitment."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class SttBackend(Protocol):
    def load(self) -> float: ...
    def unload(self) -> None: ...
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str: ...


class ParakeetMlxBackend:
    """Parakeet TDT speech recognition via mlx_audio.stt."""

    def __init__(self, model_id: str = "mlx-community/parakeet-tdt-0.6b-v2") -> None:
        self.model_id = model_id
        self._model: Any = None
        self._mx: Any = None

    def load(self) -> float:
        if self._model is not None:
            return 0.0
        import mlx.core as mx  # type: ignore[import-not-found]
        from mlx_audio.stt.utils import load_model  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        self._mx = mx
        self._model = load_model(self.model_id)
        return (time.perf_counter() - t0) * 1000.0

    def unload(self) -> None:
        self._model = None
        if self._mx is not None:
            self._mx.clear_cache()

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if audio.size == 0:
            return ""
        if self._model is None:
            self.load()
        assert self._model is not None and self._mx is not None
        arr = self._mx.array(np.asarray(audio, dtype=np.float32))
        result = self._model.generate(arr)
        text = getattr(result, "text", None)
        if text is None and isinstance(result, dict):
            text = result.get("text", "")
        return str(text or "").strip()


def longest_common_word_prefix(prev_text: str, curr_text: str) -> str:
    """Return the longest matching leading word sequence between two hypotheses."""
    prev_words = prev_text.split()
    curr_words = curr_text.split()
    shared: list[str] = []
    for pw, cw in zip(prev_words, curr_words):
        if pw.lower().rstrip(".,!?") != cw.lower().rstrip(".,!?"):
            break
        shared.append(cw)
    return " ".join(shared)


@dataclass(frozen=True, slots=True)
class TranscriptUpdate:
    full_hypothesis: str
    stable_text: str
    partial_text: str
    newly_stabilized: str


class StreamingSttSession:
    """Maintains incremental stable vs. unstable transcript prefixes during an utterance."""

    def __init__(self, backend: SttBackend, *, sample_rate: int = 16000) -> None:
        self.backend = backend
        self.sample_rate = sample_rate
        self._prev_hypothesis = ""
        self._committed_stable = ""

    def reset(self) -> None:
        self._prev_hypothesis = ""
        self._committed_stable = ""

    def update_from_audio(self, audio: np.ndarray, *, is_final: bool = False) -> TranscriptUpdate:
        hypothesis = self.backend.transcribe(audio, sample_rate=self.sample_rate).strip()
        return self.update_from_hypothesis(hypothesis, is_final=is_final)

    def update_from_hypothesis(self, hypothesis: str, *, is_final: bool = False) -> TranscriptUpdate:
        cleaned = " ".join(hypothesis.split())
        if is_final:
            new_stable = cleaned
        else:
            lcp = longest_common_word_prefix(self._prev_hypothesis, cleaned)
            # Stable prefix only grows monotonically within an utterance.
            if len(lcp) >= len(self._committed_stable):
                new_stable = lcp
            else:
                new_stable = self._committed_stable

        newly_stabilized = new_stable[len(self._committed_stable) :].strip()
        self._committed_stable = new_stable
        self._prev_hypothesis = cleaned
        partial = cleaned[len(new_stable) :].strip()
        return TranscriptUpdate(
            full_hypothesis=cleaned,
            stable_text=new_stable,
            partial_text=partial,
            newly_stabilized=newly_stabilized,
        )
