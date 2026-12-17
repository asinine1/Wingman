"""Inference and routing subsystems."""

from .cache import CacheCheckpoint, InferenceState, snapshot_hybrid_cache, restore_hybrid_cache
from .compaction import CompactionPlan, ContextPressure, evaluate_context_pressure
from .decoder import OutputStreamParser, ParsedStreamEvents, parse_tool_call_xml
from .engine import GenerationOutcome, InferenceEngine, Lfm3MlxBackend, ModelBackend, StreamDelta
from .router import DeterministicAction, ModeRouter, RouteDecision, RouteOutcome

__all__ = [
    "CacheCheckpoint",
    "CompactionPlan",
    "ContextPressure",
    "DeterministicAction",
    "GenerationOutcome",
    "InferenceEngine",
    "InferenceState",
    "Lfm3MlxBackend",
    "ModeRouter",
    "ModelBackend",
    "OutputStreamParser",
    "ParsedStreamEvents",
    "RouteDecision",
    "RouteOutcome",
    "StreamDelta",
    "evaluate_context_pressure",
    "parse_tool_call_xml",
    "restore_hybrid_cache",
    "snapshot_hybrid_cache",
]
