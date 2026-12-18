"""Streaming microphone capture and 1.0 s rolling pre-buffer."""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Protocol

import numpy as np


class RingAudioBuffer:
    """Fixed-capacity circular buffer of 16 kHz mono float32 audio."""

    def __init__(self, max_samples: int) -> None:
        self.max_samples = max(1, int(max_samples))
        self._chunks: deque[np.ndarray] = deque()
        self._total = 0

    @property
    def total_samples(self) -> int:
        return self._total

    def append(self, frame: np.ndarray) -> None:
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        self._chunks.append(arr)
        self._total += arr.size
        while self._total > self.max_samples and self._chunks:
            head = self._chunks[0]
            overflow = self._total - self.max_samples
            if head.size <= overflow:
                self._chunks.popleft()
                self._total -= head.size
            else:
                self._chunks[0] = head[overflow:]
                self._total -= overflow

    def read_all(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(list(self._chunks))

    def clear(self) -> None:
        self._chunks.clear()
        self._total = 0


class AudioCaptureSource(Protocol):
    sample_rate: int
    frame_samples: int

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def read_frame(self) -> np.ndarray | None: ...


class SoundDeviceCapture:
    """Real-time microphone capture using PortAudio / sounddevice."""

    def __init__(self, sample_rate: int = 16000, frame_samples: int = 512) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self._queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=128)
        self._stream = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        import sounddevice as sd  # type: ignore[import-not-found]

        self._loop = asyncio.get_running_loop()

        def _callback(indata, _frames, _time_info, _status) -> None:
            mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
            if self._loop is not None:
                try:
                    self._loop.call_soon_threadsafe(self._enqueue_nowait, mono)
                except RuntimeError:
                    pass

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.frame_samples,
            callback=_callback,
        )
        self._stream.start()

    def _enqueue_nowait(self, frame: np.ndarray) -> None:
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self._queue.put_nowait(frame)

    async def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        await self._queue.put(None)

    async def read_frame(self) -> np.ndarray | None:
        return await self._queue.get()
