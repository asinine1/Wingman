"""Voice Activity Detection (Silero MLX + energy fallback) with onset/hangover smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import numpy as np


class VadTransition(StrEnum):
    NONE = "NONE"
    SPEECH_START = "SPEECH_START"
    SPEECH_END = "SPEECH_END"


@dataclass(frozen=True, slots=True)
class VadResult:
    probability: float
    is_speech: bool
    transition: VadTransition = VadTransition.NONE


class VadBackend(Protocol):
    def probability(self, frame: np.ndarray, sample_rate: int = 16000) -> float: ...
    def reset(self) -> None: ...


class EnergyVadBackend:
    """Zero-dependency RMS energy VAD fallback for tests and headless runs."""

    def __init__(self, speech_rms: float = 0.02) -> None:
        self.speech_rms = speech_rms

    def probability(self, frame: np.ndarray, sample_rate: int = 16000) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame), dtype=np.float64))) if frame.size else 0.0
        # Map RMS linearly around threshold into [0, 1].
        return min(1.0, max(0.0, rms / max(self.speech_rms * 2.0, 1e-6)))

    def reset(self) -> None:
        return None


class MlxSileroVadBackend:
    """Silero VAD running via mlx_audio.vad."""

    def __init__(self, model_id: str = "mlx-community/silero-vad") -> None:
        self.model_id = model_id
        self._model: Any = None
        self._state: Any = None
        self._mx: Any = None

    def load(self) -> None:
        import mlx.core as mx  # type: ignore[import-not-found]
        from mlx_audio.vad.utils import load_model  # type: ignore[import-not-found]

        self._mx = mx
        self._model = load_model(self.model_id)
        self.reset()

    def probability(self, frame: np.ndarray, sample_rate: int = 16000) -> float:
        if self._model is None:
            self.load()
        assert self._model is not None and self._mx is not None
        arr = self._mx.array(frame[None, :], dtype=self._mx.float32)
        prob = self._model.predict_proba(arr, sample_rate)
        self._mx.eval(prob)
        return float(prob.item())

    def reset(self) -> None:
        if self._model is not None and hasattr(self._model, "reset_state"):
            self._model.reset_state()


class VoiceActivityDetector:
    """Stateful VAD state machine with onset confirmation and hangover smoothing."""

    def __init__(
        self,
        backend: VadBackend | None = None,
        *,
        sample_rate: int = 16000,
        frame_samples: int = 512,
        threshold: float = 0.5,
        onset_frames: int = 2,
        hangover_ms: int = 450,
    ) -> None:
        self.backend: VadBackend = backend or EnergyVadBackend()
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.threshold = threshold
        self.onset_frames = max(1, onset_frames)
        frame_ms = (frame_samples / max(1, sample_rate)) * 1000.0
        self.hangover_frames = max(1, int(round(hangover_ms / max(frame_ms, 1.0))))
        self._active = False
        self._consecutive_speech = 0
        self._consecutive_silence = 0

    @property
    def is_speaking(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._active = False
        self._consecutive_speech = 0
        self._consecutive_silence = 0
        self.backend.reset()

    def process_frame(self, frame: np.ndarray) -> VadResult:
        prob = self.backend.probability(frame, sample_rate=self.sample_rate)
        raw_speech = prob >= self.threshold
        transition = VadTransition.NONE

        if not self._active:
            if raw_speech:
                self._consecutive_speech += 1
                if self._consecutive_speech >= self.onset_frames:
                    self._active = True
                    self._consecutive_silence = 0
                    transition = VadTransition.SPEECH_START
            else:
                self._consecutive_speech = 0
        else:
            if raw_speech:
                self._consecutive_silence = 0
            else:
                self._consecutive_silence += 1
                if self._consecutive_silence >= self.hangover_frames:
                    self._active = False
                    self._consecutive_speech = 0
                    transition = VadTransition.SPEECH_END

        return VadResult(probability=prob, is_speech=self._active, transition=transition)
