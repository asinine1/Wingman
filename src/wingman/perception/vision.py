"""On-demand lightweight VLM (0 GB idle; loads for visual queries and evicts afterward)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Protocol


class VlmBackend(Protocol):
    @property
    def is_loaded(self) -> bool: ...
    def query(self, image_path: Path, prompt: str, *, max_tokens: int = 256) -> str: ...
    def unload(self) -> None: ...


class MlxVlmBackend:
    """On-demand MLX-VLM runner that unloads immediately after visual grounding."""

    def __init__(self, model_id: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit") -> None:
        self.model_id = model_id
        self._model: Any = None
        self._processor: Any = None
        self._mx: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        import mlx.core as mx  # type: ignore[import-not-found]
        from mlx_vlm import load  # type: ignore[import-not-found]

        self._mx = mx
        self._model, self._processor = load(self.model_id)

    def query(self, image_path: Path, prompt: str, *, max_tokens: int = 256) -> str:
        from mlx_vlm import generate  # type: ignore[import-not-found]
        from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore[import-not-found]

        self.load()
        formatted = apply_chat_template(self._processor, self._model.config, prompt, num_images=1)
        output = generate(
            self._model,
            self._processor,
            formatted,
            image=[str(image_path)],
            max_tokens=max_tokens,
            verbose=False,
        )
        return str(getattr(output, "text", output)).strip()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        if self._mx is not None:
            self._mx.clear_cache()


class OnDemandVlm:
    """Wraps a VlmBackend ensuring zero idle RAM when visual grounding isn't active."""

    def __init__(self, backend: VlmBackend | None = None, *, unload_after_query: bool = True) -> None:
        self.backend: VlmBackend = backend or MlxVlmBackend()
        self.unload_after_query = unload_after_query

    @property
    def is_loaded(self) -> bool:
        return self.backend.is_loaded

    async def inspect(self, image_path: Path, prompt: str, *, max_tokens: int = 256) -> str:
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(
                None,
                lambda: self.backend.query(image_path, prompt, max_tokens=max_tokens),
            )
        finally:
            if self.unload_after_query:
                self.backend.unload()
