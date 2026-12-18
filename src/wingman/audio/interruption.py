"""EchoGuard and full-duplex barge-in interruption controller."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class BargeInDecision:
    triggered: bool
    reason: str = ""
    spoken_prefix: str = ""


class EchoGuard:
    """Suppresses self-echo false triggers while TTS plays without blocking genuine barge-in."""

    def __init__(
        self,
        *,
        barge_in_rms_ratio: float = 1.6,
        min_barge_in_ms: int = 120,
        echo_tail_ms: int = 180,
    ) -> None:
        self.barge_in_rms_ratio = barge_in_rms_ratio
        self.min_barge_in_ms = min_barge_in_ms
        self.echo_tail_ms = echo_tail_ms
        self._tts_active = False
        self._tts_reference_rms = 0.0
        self._tts_ended_at = 0.0
        self._speech_streak_ms = 0.0

    @property
    def tts_active(self) -> bool:
        return self._tts_active

    def set_tts_playing(self, active: bool, reference_rms: float = 0.04, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        if self._tts_active and not active:
            self._tts_ended_at = current
        self._tts_active = active
        self._tts_reference_rms = reference_rms if active else 0.0
        if not active:
            self._speech_streak_ms = 0.0

    def in_echo_window(self, now: float | None = None) -> bool:
        if self._tts_active:
            return True
        current = time.monotonic() if now is None else now
        return (current - self._tts_ended_at) * 1000.0 <= self.echo_tail_ms

    def check_barge_in(
        self,
        frame: np.ndarray,
        *,
        vad_prob: float,
        frame_ms: float,
        hardware_aec_enabled: bool = False,
        now: float | None = None,
    ) -> bool:
        """Return True when sustained user speech warrants interrupting TTS."""
        if not self._tts_active:
            return False

        rms = float(np.sqrt(np.mean(np.square(frame), dtype=np.float64))) if frame.size else 0.0
        strong_enough = vad_prob >= 0.55 and (
            hardware_aec_enabled or rms >= self._tts_reference_rms * self.barge_in_rms_ratio
        )
        if strong_enough:
            self._speech_streak_ms += frame_ms
        else:
            self._speech_streak_ms = max(0.0, self._speech_streak_ms - frame_ms * 0.5)

        return self._speech_streak_ms >= self.min_barge_in_ms


class BargeInController:
    """Coordinates TTS flush + exact spoken-prefix capture on P0 user interruption."""

    def __init__(self, echo_guard: EchoGuard | None = None) -> None:
        self.echo_guard = echo_guard or EchoGuard()

    def evaluate(
        self,
        frame: np.ndarray,
        *,
        vad_prob: float,
        frame_ms: float,
        spoken_prefix_so_far: str,
        hardware_aec_enabled: bool = False,
    ) -> BargeInDecision:
        if self.echo_guard.check_barge_in(
            frame,
            vad_prob=vad_prob,
            frame_ms=frame_ms,
            hardware_aec_enabled=hardware_aec_enabled,
        ):
            return BargeInDecision(
                triggered=True,
                reason="USER_SPEECH_DURING_TTS",
                spoken_prefix=spoken_prefix_so_far,
            )
        return BargeInDecision(triggered=False)
