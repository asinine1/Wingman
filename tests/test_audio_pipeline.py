import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wingman.audio.capture import RingAudioBuffer
from wingman.audio.chunker import ActionableChunk, ActionableChunker
from wingman.audio.interruption import BargeInController, EchoGuard
from wingman.audio.stt import StreamingSttSession
from wingman.audio.tts import SpokenStreamSplitter, TtsEngine
from wingman.audio.vad import EnergyVadBackend, VadTransition, VoiceActivityDetector
from wingman.audio.voice_loop import VoiceCallbacks, VoiceLoop
from wingman.config import WingmanConfig
from wingman.inference.engine import InferenceEngine
from wingman.inference.router import ModeRouter
from wingman.memory.keychain import InMemorySecretBackend, KeychainStore
from wingman.runtime.orchestrator import TurnOrchestrator


def test_ring_audio_buffer_wraps_cleanly() -> None:
    buf = RingAudioBuffer(max_samples=10)
    buf.append(np.arange(6, dtype=np.float32))
    buf.append(np.arange(6, 14, dtype=np.float32))
    assert buf.total_samples == 10
    assert np.array_equal(buf.read_all(), np.arange(4, 14, dtype=np.float32))


def test_vad_onset_and_hangover_transitions() -> None:
    vad = VoiceActivityDetector(
        EnergyVadBackend(speech_rms=0.02),
        sample_rate=16000,
        frame_samples=512,
        onset_frames=2,
        hangover_ms=64,  # 2 frames
    )
    loud = np.full(512, 0.1, dtype=np.float32)
    quiet = np.zeros(512, dtype=np.float32)

    assert vad.process_frame(loud).transition == VadTransition.NONE
    assert vad.process_frame(loud).transition == VadTransition.SPEECH_START
    assert vad.is_speech_active if hasattr(vad, "is_speech_active") else vad.is_speaking is True
    assert vad.process_frame(quiet).transition == VadTransition.NONE
    assert vad.process_frame(quiet).transition == VadTransition.SPEECH_END
    assert vad.is_speaking is False


def test_streaming_stt_and_actionable_chunker_classroom_example() -> None:
    class _StubStt:
        def load(self) -> float:
            return 0.0

        def unload(self) -> None:
            return None

        def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
            return ""

    stt = StreamingSttSession(_StubStt())
    chunker = ActionableChunker(pause_threshold_ms=250)

    # Partial hypotheses stabilize "open google classroom and"
    u1 = stt.update_from_hypothesis("open google classroom and scroll")
    assert u1.stable_text == ""
    u2 = stt.update_from_hypothesis("open google classroom and scroll to")
    assert u2.stable_text == "open google classroom and scroll"
    assert u2.partial_text == "to"

    c1 = chunker.feed(u2.stable_text, silence_ms=0.0, is_final=False)
    assert [c.text for c in c1] == ["open google classroom"]
    assert c1[0].is_final is False

    # Incomplete trailing phrase ("scroll to") should NOT fire even on pause
    u3 = stt.update_from_hypothesis("open google classroom and scroll to")
    c2 = chunker.feed(u3.stable_text, silence_ms=300.0, is_final=False)
    assert c2 == []

    # Final flush emits remaining clause
    u4 = stt.update_from_hypothesis("open google classroom and scroll to math section", is_final=True)
    c3 = chunker.feed(u4.stable_text, is_final=True)
    assert [c.text for c in c3] == ["scroll to math section"]
    assert c3[0].is_final is True


def test_spoken_stream_splitter_and_echo_barge_in() -> None:
    splitter = SpokenStreamSplitter(min_clause_chars=20)
    phrases = splitter.feed("**Opening** Classroom now. Let me ")
    assert phrases == ["Opening Classroom now."]
    phrases2 = splitter.feed("scroll down to your math assignment, ")
    assert phrases2 == ["Let me scroll down to your math assignment,"]
    phrases3 = splitter.flush()
    assert phrases3 == ["then open it"] or phrases3 == []
    assert splitter.spoken_prefix.startswith("Opening Classroom now.")

    guard = EchoGuard(barge_in_rms_ratio=1.5, min_barge_in_ms=90)
    barge = BargeInController(guard)
    guard.set_tts_playing(True, reference_rms=0.05)

    # Echo-level audio should NOT trigger barge-in
    echo_frame = np.full(512, 0.04, dtype=np.float32)
    assert not barge.evaluate(echo_frame, vad_prob=0.8, frame_ms=32.0, spoken_prefix_so_far="Opening").triggered

    # Sustained louder user speech DOES trigger barge-in after >= 90 ms
    user_frame = np.full(512, 0.12, dtype=np.float32)
    assert not barge.evaluate(user_frame, vad_prob=0.9, frame_ms=32.0, spoken_prefix_so_far="Opening").triggered
    assert not barge.evaluate(user_frame, vad_prob=0.9, frame_ms=32.0, spoken_prefix_so_far="Opening").triggered
    dec = barge.evaluate(user_frame, vad_prob=0.9, frame_ms=32.0, spoken_prefix_so_far="Opening Classroom.")
    assert dec.triggered is True
    assert dec.spoken_prefix == "Opening Classroom."


@pytest.mark.asyncio
async def test_tts_stop_immediately_captures_spoken_prefix() -> None:
    class _SlowTtsBackend:
        sample_rate = 24000

        def __init__(self) -> None:
            self.stopped = False

        def load(self) -> float:
            return 0.0

        def unload(self) -> None:
            return None

        def synthesize(self, text: str, *, voice: str, speed: float) -> np.ndarray:
            return np.full(2400, 0.05, dtype=np.float32)

        async def play(self, audio: np.ndarray, sample_rate: int) -> None:
            await asyncio.sleep(0.2)

        def stop_playback(self) -> None:
            self.stopped = True

    guard = EchoGuard()
    backend = _SlowTtsBackend()
    tts = TtsEngine(backend, echo_guard=guard)
    try:
        await tts.enqueue_phrase("First sentence.")
        await tts.enqueue_phrase("Second sentence.")
        await asyncio.sleep(0.03)
        assert tts.is_speaking is True
        prefix = tts.stop_immediately()
        assert backend.stopped is True
        assert prefix == "First sentence."
        assert tts.is_speaking is False
    finally:
        await tts.shutdown()


class _FakeKVCache:
    def __init__(self) -> None:
        self.offset = 0

    def trim(self, n: int) -> int:
        self.offset -= n
        return n


@dataclass
class _FakeArraysCache:
    state: list[list[int]]


class _FakeLfmBackend:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self._idx = 0
        self._vocab = {"<|eos|>": 0}
        self._rev = {0: "<|eos|>"}
        self._queue: list[int] = []

    @property
    def eos_token_id(self) -> int:
        return 0

    @property
    def active_memory_mb(self) -> float:
        return 128.0

    @property
    def peak_memory_mb(self) -> float:
        return 128.0

    def load(self) -> float:
        return 1.0

    def unload(self) -> None:
        return None

    def make_cache(self) -> list[Any]:
        return [_FakeArraysCache(state=[[0]]), _FakeKVCache()]

    def encode(self, text: str) -> list[int]:
        out = []
        for ch in text:
            if ch not in self._vocab:
                tid = len(self._vocab)
                self._vocab[ch] = tid
                self._rev[tid] = ch
            out.append(self._vocab[ch])
        return out

    def decode_token(self, token_id: int) -> str:
        return self._rev[token_id]

    def format_chat(self, messages, *, tools=None, add_generation_prompt=True, enable_thinking=False) -> str:
        return messages[0]["content"]

    def prefill(self, cache, token_ids, chunk_size: int = 512):
        text = "".join(self._rev.get(i, "") for i in token_ids)
        cache[1].offset += len(token_ids)
        if "<|im_start|>assistant" in text and self._idx < len(self.responses):
            self._queue = self.encode(self.responses[self._idx]) + [0]
            self._idx += 1
        return 0

    def step(self, cache, token_id):
        cache[1].offset += 1
        return 0

    def sample(self, logits, temperature: float = 0.2) -> int:
        return self._queue.pop(0) if self._queue else 0

    def clear_metal_cache(self) -> None:
        return None


@pytest.mark.asyncio
async def test_voice_loop_executes_safe_mid_utterance_chunk_and_defers_unsafe_tool(tmp_path: Path) -> None:
    cfg = WingmanConfig.load(home=tmp_path)
    cfg.inference.warmup_batch_sizes = [1]

    # Chunk 1 (mid-utterance) tries run_shell (blocked!) then get_current_time (safe -> runs!)
    # Chunk 2 (final) speaks a reply via TTS.
    backend = _FakeLfmBackend(
        [
            "<tool_call>\n<function=activate_skill>\n<parameter=skill_name>\nsystem\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=run_shell>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
            "Checking time.",
            "Opened and checked.",
        ]
    )

    class _StubRouter:
        def invoke(self, text: str) -> str:
            return "DIRECT"

    orch = TurnOrchestrator(
        cfg,
        engine=InferenceEngine(cfg.inference, backend=backend),
        router=ModeRouter(backend=_StubRouter()),
        keychain=KeychainStore(backend=InMemorySecretBackend()),
    )

    # Scripted STT progression across incremental polls + final
    stt_script = [
        "open google classroom and",
        "open google classroom and check time",
        "open google classroom and check time now",
    ]

    class _ScriptedStt:
        def __init__(self) -> None:
            self.calls = 0

        def load(self) -> float:
            return 0.0

        def unload(self) -> None:
            return None

        def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
            idx = min(self.calls, len(stt_script) - 1)
            self.calls += 1
            return stt_script[idx]

    spoken_out: list[str] = []

    class _ScriptedTts:
        sample_rate = 24000

        def load(self) -> float:
            return 0.0

        def unload(self) -> None:
            return None

        def synthesize(self, text: str, *, voice: str, speed: float) -> np.ndarray:
            return np.full(240, 0.02, dtype=np.float32)

        async def play(self, audio: np.ndarray, sample_rate: int) -> None:
            return None

        def stop_playback(self) -> None:
            return None

    class _ScriptedCapture:
        sample_rate = 16000
        frame_samples = 512

        def __init__(self) -> None:
            loud = np.full(512, 0.1, dtype=np.float32)
            quiet = np.zeros(512, dtype=np.float32)
            # 2 loud frames -> SPEECH_START, 16 loud frames -> incremental STT polls, 15 quiet -> SPEECH_END
            self.frames: list[np.ndarray | None] = [loud] * 18 + [quiet] * 16 + [None]

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def read_frame(self) -> np.ndarray | None:
            await asyncio.sleep(0.001)
            return self.frames.pop(0) if self.frames else None

    chunks_seen: list[ActionableChunk] = []
    await orch.startup()
    loop = VoiceLoop(
        orch,
        cfg.audio,
        capture=_ScriptedCapture(),
        vad_backend=EnergyVadBackend(speech_rms=0.02),
        stt_backend=_ScriptedStt(),
        tts_backend=_ScriptedTts(),
        callbacks=VoiceCallbacks(
            on_chunk=chunks_seen.append,
            on_spoken_phrase=spoken_out.append,
        ),
        stt_poll_ms=200,
    )
    try:
        await loop.run()
        await loop.tts.wait_until_idle()
        assert len(chunks_seen) == 2
        assert chunks_seen[0].text == "open google classroom" and chunks_seen[0].is_final is False
        assert chunks_seen[1].text == "check time now"

        # Verify run_shell was NOT executed mid-utterance (blocked by MID_UTTERANCE_DEFERRED),
        # while safe get_current_time WAS executed and logged in Black Box!
        calls = orch.blackbox.recent_tool_calls()
        tool_names = [c["tool_name"] for c in calls]
        assert "get_current_time" in tool_names
        assert "run_shell" not in tool_names
        assert spoken_out == ["Opened and checked."]
    finally:
        await orch.shutdown()
