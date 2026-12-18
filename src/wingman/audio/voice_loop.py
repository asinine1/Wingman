"""Full-duplex VoiceLoop: Capture -> VAD -> EchoGuard/Barge-in -> STT -> ActionableChunker -> Orchestrator -> TTS."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from wingman.config import AudioConfig
from wingman.inference.engine import StreamDelta
from wingman.runtime.events import Event, EventType, Priority
from wingman.runtime.session import is_goodbye_utterance

if TYPE_CHECKING:
    from wingman.runtime.orchestrator import TurnOrchestrator, TurnResult

from .capture import AudioCaptureSource, RingAudioBuffer, SoundDeviceCapture
from .chunker import ActionableChunk, ActionableChunker, is_safe_mid_utterance_tool
from .interruption import BargeInController, EchoGuard
from .stt import ParakeetMlxBackend, SttBackend, StreamingSttSession
from .tts import KokoroMlxBackend, SpokenStreamSplitter, TtsBackend, TtsEngine
from .vad import VadBackend, VadTransition, VoiceActivityDetector


@dataclass(slots=True)
class VoiceCallbacks:
    on_partial: Callable[[str], None] | None = None
    on_chunk: Callable[[ActionableChunk], None] | None = None
    on_barge_in: Callable[[str], None] | None = None
    on_spoken_phrase: Callable[[str], None] | None = None
    on_goodbye: Callable[[], None] | None = None


class VoiceLoop:
    """Coordinates full-duplex audio I/O with live actionable-chunk execution."""

    def __init__(
        self,
        orchestrator: TurnOrchestrator,
        config: AudioConfig | None = None,
        *,
        capture: AudioCaptureSource | None = None,
        vad_backend: VadBackend | None = None,
        stt_backend: SttBackend | None = None,
        tts_backend: TtsBackend | None = None,
        callbacks: VoiceCallbacks | None = None,
        hardware_aec_enabled: bool = False,
        stt_poll_ms: int = 240,
    ) -> None:
        self.orchestrator = orchestrator
        self.config = config or orchestrator.config.audio
        self.callbacks = callbacks or VoiceCallbacks()
        self.hardware_aec_enabled = hardware_aec_enabled
        self.stt_poll_ms = stt_poll_ms

        self.capture: AudioCaptureSource = capture or SoundDeviceCapture(
            sample_rate=self.config.sample_rate,
            frame_samples=512,
        )
        self.prebuffer = RingAudioBuffer(int(self.config.prebuffer_seconds * self.config.sample_rate))
        self.vad = VoiceActivityDetector(
            vad_backend,
            sample_rate=self.config.sample_rate,
            frame_samples=self.capture.frame_samples,
        )
        self.echo_guard = EchoGuard(min_barge_in_ms=self.config.barge_in_min_speech_ms)
        self.barge_in = BargeInController(self.echo_guard)
        self.stt_backend: SttBackend = stt_backend or ParakeetMlxBackend(self.config.stt_model)
        self.stt = StreamingSttSession(self.stt_backend, sample_rate=self.config.sample_rate)
        self.chunker = ActionableChunker(pause_threshold_ms=self.config.actionable_pause_ms)

        tts_be: TtsBackend = tts_backend or KokoroMlxBackend(self.config.tts_model)
        self.tts = TtsEngine(
            tts_be,
            voice=self.config.tts_voice,
            speed=self.config.speech_rate,
            echo_guard=self.echo_guard,
        )
        self.splitter = SpokenStreamSplitter()

        self._utterance_frames: list[np.ndarray] = []
        self._ms_since_stt = 0.0
        self._silence_ms_in_speech = 0.0
        self._last_spoken_prefix = ""
        self._chunk_queue: asyncio.Queue[ActionableChunk] = asyncio.Queue()
        self._chunk_worker_task: asyncio.Task[None] | None = None
        self._held_phrases: list[str] = []
        self._stopped = False

    async def run(self) -> None:
        """Run the full-duplex capture/inference/playback loop until capture ends or goodbye."""
        self._stopped = False
        self._chunk_worker_task = asyncio.create_task(self._run_chunk_worker(), name="wingman-voice-chunks")
        await self.capture.start()
        frame_ms = (self.capture.frame_samples / max(1, self.config.sample_rate)) * 1000.0

        try:
            while not self._stopped:
                frame = await self.capture.read_frame()
                if frame is None:
                    break
                await self.process_frame(frame, frame_ms=frame_ms)
        finally:
            await self.stop()

    async def stop(self) -> None:
        self._stopped = True
        if self._chunk_worker_task is not None and not self._chunk_worker_task.done():
            await self._chunk_queue.join()
            self._chunk_worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._chunk_worker_task
            self._chunk_worker_task = None
        await self.capture.stop()
        await self.tts.shutdown()

    async def process_frame(self, frame: np.ndarray, *, frame_ms: float = 32.0) -> None:
        """Process a single 16 kHz mono frame through VAD, barge-in, STT, and chunker."""
        self.prebuffer.append(frame)
        vad_res = self.vad.process_frame(frame)

        # 1. Check barge-in while TTS is speaking
        if self.tts.is_speaking:
            decision = self.barge_in.evaluate(
                frame,
                vad_prob=vad_res.probability,
                frame_ms=frame_ms,
                spoken_prefix_so_far=self.tts.spoken_prefix,
                hardware_aec_enabled=self.hardware_aec_enabled,
            )
            if decision.triggered:
                self._last_spoken_prefix = self.tts.stop_immediately()
                self.orchestrator.session.bump_epoch()
                self.orchestrator.engine.request_interrupt()
                await self.orchestrator.executor.handle_p0_halt()
                await self.orchestrator.bus.publish(
                    Event(
                        type=EventType.USER_INTERRUPT,
                        source="audio.barge_in",
                        session_id=self.orchestrator.session.session_id,
                        priority=Priority.P0_CRITICAL,
                        epoch=self.orchestrator.session.generation_epoch,
                        payload={"spoken_prefix": self._last_spoken_prefix},
                    )
                )
                if self.callbacks.on_barge_in is not None:
                    self.callbacks.on_barge_in(self._last_spoken_prefix)

        # 2. Ignore echo tail while TTS plays and no barge-in occurred
        if self.echo_guard.in_echo_window() and vad_res.transition == VadTransition.NONE and not self.vad.is_speaking:
            return

        if vad_res.transition == VadTransition.SPEECH_START:
            self.stt.reset()
            self.chunker.reset()
            self._utterance_frames = [self.prebuffer.read_all()]
            self._ms_since_stt = 0.0
            self._silence_ms_in_speech = 0.0
            await self.orchestrator.bus.publish(
                Event(
                    type=EventType.SPEECH_START,
                    source="audio.vad",
                    session_id=self.orchestrator.session.session_id,
                    epoch=self.orchestrator.session.generation_epoch,
                )
            )
            return

        if self.vad.is_speaking:
            self._utterance_frames.append(frame)
            self._ms_since_stt += frame_ms
            if vad_res.probability < self.vad.threshold:
                self._silence_ms_in_speech += frame_ms
            else:
                self._silence_ms_in_speech = 0.0

            if vad_res.transition == VadTransition.SPEECH_END:
                await self._finalize_utterance()
            elif self._ms_since_stt >= self.stt_poll_ms:
                self._ms_since_stt = 0.0
                await self._step_incremental_stt()
        elif vad_res.transition == VadTransition.SPEECH_END:
            await self._finalize_utterance()

    async def _step_incremental_stt(self) -> None:
        audio = np.concatenate(self._utterance_frames) if self._utterance_frames else np.zeros(0, dtype=np.float32)
        loop = asyncio.get_running_loop()
        update = await loop.run_in_executor(None, lambda: self.stt.update_from_audio(audio, is_final=False))

        if update.partial_text or update.stable_text:
            if self.callbacks.on_partial is not None:
                self.callbacks.on_partial(update.full_hypothesis)
            await self.orchestrator.bus.publish(
                Event(
                    type=EventType.TRANSCRIPT_PARTIAL,
                    source="audio.stt",
                    session_id=self.orchestrator.session.session_id,
                    payload={"text": update.full_hypothesis},
                )
            )

        if update.stable_text:
            chunks = self.chunker.feed(
                update.stable_text,
                silence_ms=self._silence_ms_in_speech,
                is_final=False,
            )
            for chunk in chunks:
                await self._enqueue_chunk(chunk)

    async def _finalize_utterance(self) -> None:
        audio = np.concatenate(self._utterance_frames) if self._utterance_frames else np.zeros(0, dtype=np.float32)
        self._utterance_frames = []
        loop = asyncio.get_running_loop()
        update = await loop.run_in_executor(None, lambda: self.stt.update_from_audio(audio, is_final=True))

        await self.orchestrator.bus.publish(
            Event(
                type=EventType.SPEECH_END,
                source="audio.vad",
                session_id=self.orchestrator.session.session_id,
                epoch=self.orchestrator.session.generation_epoch,
                payload={"text": update.stable_text},
            )
        )
        chunks = self.chunker.feed(update.stable_text, is_final=True)
        if chunks:
            self._held_phrases.clear()
            for chunk in chunks:
                await self._enqueue_chunk(chunk)
        elif self._held_phrases:
            await self._flush_held_phrases()

    async def _flush_held_phrases(self) -> None:
        held = list(self._held_phrases)
        self._held_phrases.clear()
        for p in held:
            if self.callbacks.on_spoken_phrase is not None:
                self.callbacks.on_spoken_phrase(p)
            await self.tts.enqueue_phrase(p)

    async def _enqueue_chunk(self, chunk: ActionableChunk) -> None:
        if self.callbacks.on_chunk is not None:
            self.callbacks.on_chunk(chunk)
        await self.orchestrator.bus.publish(
            Event(
                type=EventType.TRANSCRIPT_CHUNK,
                source="audio.chunker",
                session_id=self.orchestrator.session.session_id,
                epoch=self.orchestrator.session.generation_epoch,
                payload={"text": chunk.text, "is_final": chunk.is_final, "reason": chunk.reason},
            )
        )
        await self._chunk_queue.put(chunk)

    async def _run_chunk_worker(self) -> None:
        while True:
            chunk = await self._chunk_queue.get()
            try:
                await self._execute_chunk(chunk)
            finally:
                self._chunk_queue.task_done()

    async def _execute_chunk(self, chunk: ActionableChunk) -> TurnResult | None:
        if chunk.is_final and is_goodbye_utterance(chunk.text):
            self._stopped = True
            if self.callbacks.on_goodbye is not None:
                self.callbacks.on_goodbye()
            return None

        self.splitter.reset()
        self.tts.clear_spoken_history()
        self._held_phrases.clear()
        loop = asyncio.get_running_loop()

        def _on_delta(delta: StreamDelta) -> None:
            if delta.spoken_delta:
                phrases = self.splitter.feed(delta.spoken_delta)
                if not chunk.is_final and self.vad.is_speaking:
                    self._held_phrases.extend(phrases)
                    return
                for p in phrases:
                    if self.callbacks.on_spoken_phrase is not None:
                        self.callbacks.on_spoken_phrase(p)
                    loop.call_soon_threadsafe(lambda txt=p: asyncio.create_task(self.tts.enqueue_phrase(txt)))

        res = await self.orchestrator.run_turn(
            chunk.text,
            mid_utterance=not chunk.is_final,
            on_delta=_on_delta,
        )

        if res.outcome and not res.outcome.interrupted:
            flushed = self.splitter.flush()
            if chunk.is_final or not self.vad.is_speaking:
                to_speak = list(self._held_phrases) + flushed
                self._held_phrases.clear()
                for p in to_speak:
                    if self.callbacks.on_spoken_phrase is not None:
                        self.callbacks.on_spoken_phrase(p)
                    await self.tts.enqueue_phrase(p)
            else:
                self._held_phrases.extend(flushed)
        return res


def filter_mid_utterance_tool(tool_name: str, is_final_chunk: bool) -> bool:
    """Return True if `tool_name` is authorized to execute for this chunk."""
    if is_final_chunk:
        return True
    return is_safe_mid_utterance_tool(tool_name)
