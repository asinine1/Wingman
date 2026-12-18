"""Kokoro 82M phrase-streaming TTS and SpokenStreamSplitter."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from typing import Any, Protocol

import numpy as np

from .interruption import EchoGuard

_MARKDOWN_STRIP_RE = re.compile(r"[`*_#]+")
_SENTENCE_BREAK_RE = re.compile(r"([.!?]+(?:\s|$)|\n+)")
_CLAUSE_BREAK_RE = re.compile(r"([,;:]\s+)")


def clean_for_speech(text: str) -> str:
    cleaned = _MARKDOWN_STRIP_RE.sub("", text)
    return " ".join(cleaned.split()).strip()


class SpokenStreamSplitter:
    """Segments streamed LLM text into natural phrase chunks for low-latency TTS."""

    def __init__(self, *, min_clause_chars: int = 24) -> None:
        self.min_clause_chars = min_clause_chars
        self._buf = ""
        self.dispatched_phrases: list[str] = []

    @property
    def spoken_prefix(self) -> str:
        return " ".join(self.dispatched_phrases).strip()

    def reset(self) -> None:
        self._buf = ""
        self.dispatched_phrases.clear()

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        out: list[str] = []

        while self._buf:
            m_sent = _SENTENCE_BREAK_RE.search(self._buf)
            if m_sent is not None:
                phrase = clean_for_speech(self._buf[: m_sent.end()])
                self._buf = self._buf[m_sent.end() :]
                if phrase:
                    self.dispatched_phrases.append(phrase)
                    out.append(phrase)
                continue

            if len(self._buf) >= self.min_clause_chars:
                m_clause = _CLAUSE_BREAK_RE.search(self._buf)
                if m_clause is not None and m_clause.end() >= self.min_clause_chars // 2:
                    phrase = clean_for_speech(self._buf[: m_clause.end()])
                    self._buf = self._buf[m_clause.end() :]
                    if phrase:
                        self.dispatched_phrases.append(phrase)
                        out.append(phrase)
                    continue
            break

        return out

    def flush(self) -> list[str]:
        phrase = clean_for_speech(self._buf)
        self._buf = ""
        if not phrase:
            return []
        self.dispatched_phrases.append(phrase)
        return [phrase]


class TtsBackend(Protocol):
    sample_rate: int

    def load(self) -> float: ...
    def unload(self) -> None: ...
    def synthesize(self, text: str, *, voice: str, speed: float) -> np.ndarray: ...
    async def play(self, audio: np.ndarray, sample_rate: int) -> None: ...
    def stop_playback(self) -> None: ...


class KokoroMlxBackend:
    """Kokoro 82M speech synthesis via mlx_audio.tts + sounddevice output."""

    sample_rate: int = 24000

    def __init__(self, model_id: str = "mlx-community/Kokoro-82M-bf16") -> None:
        self.model_id = model_id
        self._model: Any = None
        self._mx: Any = None

    def load(self) -> float:
        if self._model is not None:
            return 0.0
        import mlx.core as mx  # type: ignore[import-not-found]
        from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        self._mx = mx
        self._model = load_model(self.model_id)
        return (time.perf_counter() - t0) * 1000.0

    def unload(self) -> None:
        self.stop_playback()
        self._model = None
        if self._mx is not None:
            self._mx.clear_cache()

    def synthesize(self, text: str, *, voice: str = "af_heart", speed: float = 1.0) -> np.ndarray:
        if not text.strip():
            return np.zeros(0, dtype=np.float32)
        if self._model is None:
            self.load()
        assert self._model is not None
        chunks: list[np.ndarray] = []
        for res in self._model.generate(text=text, voice=voice, speed=speed, lang_code="a"):
            audio = getattr(res, "audio", None)
            if audio is not None:
                chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)

    async def play(self, audio: np.ndarray, sample_rate: int) -> None:
        if audio.size == 0:
            return
        import sounddevice as sd  # type: ignore[import-not-found]

        loop = asyncio.get_running_loop()

        def _play_blocking() -> None:
            sd.play(audio, samplerate=sample_rate, blocking=True)

        await loop.run_in_executor(None, _play_blocking)

    def stop_playback(self) -> None:
        try:
            import sounddevice as sd  # type: ignore[import-not-found]

            sd.stop()
        except Exception:
            pass


class TtsEngine:
    """Asynchronous phrase-level TTS queue with immediate P0 cancellation."""

    def __init__(
        self,
        backend: TtsBackend | None = None,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        echo_guard: EchoGuard | None = None,
    ) -> None:
        self.backend: TtsBackend = backend or KokoroMlxBackend()
        self.voice = voice
        self.speed = speed
        self.echo_guard = echo_guard
        self._queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        self._epoch = 0
        self._worker: asyncio.Task[None] | None = None
        self._spoken_phrases: list[str] = []
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def spoken_prefix(self) -> str:
        return " ".join(self._spoken_phrases).strip()

    def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run_worker(), name="wingman-tts")

    async def enqueue_phrase(self, phrase: str) -> None:
        cleaned = phrase.strip()
        if not cleaned:
            return
        self.start()
        await self._queue.put((self._epoch, cleaned))

    def clear_spoken_history(self) -> None:
        self._spoken_phrases.clear()

    def stop_immediately(self) -> str:
        """Halt active playback and flush pending phrases in <20 ms. Returns spoken prefix."""
        self._epoch += 1
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self.backend.stop_playback()
        self._speaking = False
        if self.echo_guard is not None:
            self.echo_guard.set_tts_playing(False)
        return self.spoken_prefix

    async def wait_until_idle(self) -> None:
        while self._speaking or not self._queue.empty():
            await asyncio.sleep(0.01)

    async def shutdown(self) -> None:
        self.stop_immediately()
        if self._worker is not None and not self._worker.done():
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    async def _run_worker(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            epoch, phrase = await self._queue.get()
            if epoch != self._epoch:
                continue
            self._speaking = True
            audio = await loop.run_in_executor(
                None,
                lambda p=phrase: self.backend.synthesize(p, voice=self.voice, speed=self.speed),
            )
            if epoch != self._epoch:
                self._speaking = False
                continue

            rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64))) if audio.size else 0.0
            if self.echo_guard is not None:
                self.echo_guard.set_tts_playing(True, reference_rms=max(rms, 0.01))
            self._spoken_phrases.append(phrase)
            try:
                await self.backend.play(audio, self.backend.sample_rate)
            finally:
                if self._queue.empty() or epoch != self._epoch:
                    self._speaking = False
                    if self.echo_guard is not None:
                        self.echo_guard.set_tts_playing(False)
