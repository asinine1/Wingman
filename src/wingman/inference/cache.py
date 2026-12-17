"""Hybrid KV + recurrent/conv cache checkpointing and context state tracking."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Literal

ReasoningMode = Literal["DIRECT", "THINK"]


@dataclass(slots=True)
class CacheLayerSnapshot:
    kind: Literal["arrays", "rotating_kv", "kv", "other"]
    data: Any


@dataclass(slots=True)
class CacheCheckpoint:
    """Lightweight snapshot of hybrid LFM3 cache state.

    Full-attention KVCache layers trim in place by offset (`O(1)` metadata),
    while conv (`ArraysCache`) and sliding-window (`RotatingKVCache`) tensors
    are copied (~8 MB total for LFM3-1.7B).
    """

    name: str
    token_count: int
    epoch: int
    layers: list[CacheLayerSnapshot]
    nbytes: int = 0


def _try_import_mlx():
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
        return mx
    except ImportError:
        return None


def _eval_arrays(mx: Any, arrays: list[Any]) -> None:
    if mx is not None and arrays:
        mx.eval(*arrays)


def _clone_tensor(mx: Any, val: Any) -> Any:
    if val is None:
        return None
    if mx is not None and isinstance(val, mx.array):
        return mx.array(val)
    return copy.deepcopy(val)


def _tensor_nbytes(val: Any) -> int:
    if val is None:
        return 0
    return int(getattr(val, "nbytes", 0))


def snapshot_hybrid_cache(
    cache: list[Any],
    *,
    name: str,
    token_count: int,
    epoch: int,
) -> CacheCheckpoint:
    """Snapshot hybrid layer caches (`ArraysCache`, `RotatingKVCache`, `KVCache`)."""
    mx = _try_import_mlx()
    layers: list[CacheLayerSnapshot] = []
    arrays_to_eval: list[Any] = []
    total_bytes = 0

    for layer_cache in cache:
        cls_name = type(layer_cache).__name__
        if cls_name == "ArraysCache" or (hasattr(layer_cache, "state") and not hasattr(layer_cache, "keys")):
            cloned_state = [_clone_tensor(mx, x) for x in layer_cache.state]
            for x in cloned_state:
                if x is not None:
                    total_bytes += _tensor_nbytes(x)
                    if mx is not None and isinstance(x, mx.array):
                        arrays_to_eval.append(x)
            layers.append(CacheLayerSnapshot(kind="arrays", data=cloned_state))
        elif cls_name == "RotatingKVCache" or hasattr(layer_cache, "_idx"):
            k = _clone_tensor(mx, getattr(layer_cache, "keys", None))
            v = _clone_tensor(mx, getattr(layer_cache, "values", None))
            for x in (k, v):
                if x is not None:
                    total_bytes += _tensor_nbytes(x)
                    if mx is not None and isinstance(x, mx.array):
                        arrays_to_eval.append(x)
            layers.append(
                CacheLayerSnapshot(
                    kind="rotating_kv",
                    data=(k, v, int(layer_cache.offset), int(layer_cache._idx)),
                )
            )
        elif cls_name == "KVCache" or hasattr(layer_cache, "trim"):
            layers.append(CacheLayerSnapshot(kind="kv", data=int(layer_cache.offset)))
        else:
            layers.append(CacheLayerSnapshot(kind="other", data=copy.deepcopy(layer_cache)))

    _eval_arrays(mx, arrays_to_eval)
    return CacheCheckpoint(
        name=name,
        token_count=token_count,
        epoch=epoch,
        layers=layers,
        nbytes=total_bytes,
    )


def restore_hybrid_cache(cache: list[Any], checkpoint: CacheCheckpoint) -> int:
    """Restore a hybrid cache from a `CacheCheckpoint` and return restored token_count."""
    if len(cache) != len(checkpoint.layers):
        raise ValueError(
            f"Cache layer mismatch: live={len(cache)} vs checkpoint={len(checkpoint.layers)}"
        )

    mx = _try_import_mlx()
    for layer_cache, snap in zip(cache, checkpoint.layers):
        if snap.kind == "arrays":
            layer_cache.state = [_clone_tensor(mx, x) for x in snap.data]
        elif snap.kind == "rotating_kv":
            k, v, offset, idx = snap.data
            layer_cache.keys = _clone_tensor(mx, k)
            layer_cache.values = _clone_tensor(mx, v)
            layer_cache.offset = offset
            layer_cache._idx = idx
        elif snap.kind == "kv":
            target_offset = int(snap.data)
            delta = int(layer_cache.offset) - target_offset
            if delta > 0:
                layer_cache.trim(delta)
            elif delta < 0:
                raise ValueError(
                    f"Cannot restore KVCache forward from offset {layer_cache.offset} to {target_offset}"
                )
    return checkpoint.token_count


@dataclass(slots=True)
class InferenceState:
    """Tracks committed tokens, active checkpoints, and current context metrics."""

    committed_tokens: list[int] = field(default_factory=list)
    checkpoints: dict[str, CacheCheckpoint] = field(default_factory=dict)
    reasoning_mode: ReasoningMode = "DIRECT"
    active_skills: set[str] = field(default_factory=set)
    last_turn_spoken_prefix: str = ""
    compaction_count: int = 0

    @property
    def context_tokens(self) -> int:
        return len(self.committed_tokens)

    def save_checkpoint(self, cache: list[Any], name: str, epoch: int) -> CacheCheckpoint:
        ckpt = snapshot_hybrid_cache(
            cache,
            name=name,
            token_count=len(self.committed_tokens),
            epoch=epoch,
        )
        self.checkpoints[name] = ckpt
        return ckpt

    def restore_checkpoint(self, cache: list[Any], name: str) -> CacheCheckpoint:
        if name not in self.checkpoints:
            raise KeyError(f"Unknown cache checkpoint: {name!r}")
        ckpt = self.checkpoints[name]
        restored_len = restore_hybrid_cache(cache, ckpt)
        del self.committed_tokens[restored_len:]
        return ckpt
