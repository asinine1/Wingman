"""Typed event definitions and priority scheduling levels."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any


class Priority(IntEnum):
    """Scheduling priorities matching the Wingman EventBus contract."""

    P0_CRITICAL = 0  # Emergency stop, cancellation, barge-in
    P1_USER = 1  # New user text/speech instructions, confirmations
    P2_TASK_IO = 2  # Tool results required by active turns
    P3_ENV = 3  # Coalesced UI / browser / window updates
    P4_BACKGROUND = 4  # Autopilot background task notifications & triggers
    P5_HOUSEKEEPING = 5  # Idle ticks, compaction, model unloading


class EventType(StrEnum):
    # Audio / Cabin input
    SPEECH_START = "SPEECH_START"
    TRANSCRIPT_PARTIAL = "TRANSCRIPT_PARTIAL"
    TRANSCRIPT_CHUNK = "TRANSCRIPT_CHUNK"
    TRANSCRIPT_STABLE = "TRANSCRIPT_STABLE"
    SPEECH_END = "SPEECH_END"
    TEXT_INPUT = "TEXT_INPUT"
    USER_INTERRUPT = "USER_INTERRUPT"
    USER_CANCEL = "USER_CANCEL"

    # Environment
    APP_CHANGED = "APP_CHANGED"
    WINDOW_CHANGED = "WINDOW_CHANGED"
    TAB_CHANGED = "TAB_CHANGED"
    UI_UPDATE = "UI_UPDATE"
    PAGE_NAVIGATED = "PAGE_NAVIGATED"
    SCREEN_CHANGED = "SCREEN_CHANGED"

    # Execution
    TOOL_STARTED = "TOOL_STARTED"
    TOOL_COMPLETED = "TOOL_COMPLETED"
    TOOL_FAILED = "TOOL_FAILED"
    ACTION_CANCELLED = "ACTION_CANCELLED"
    CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"
    CONFIRMATION_RESPONSE = "CONFIRMATION_RESPONSE"

    # Fleet / Autopilot delegation
    AGENT_TASK_STARTED = "AGENT_TASK_STARTED"
    AGENT_TASK_PROGRESS = "AGENT_TASK_PROGRESS"
    AGENT_TASK_COMPLETED = "AGENT_TASK_COMPLETED"
    AGENT_TASK_FAILED = "AGENT_TASK_FAILED"
    TRIGGER_FIRED = "TRIGGER_FIRED"

    # Lifecycle & inference
    SESSION_STARTED = "SESSION_STARTED"
    SESSION_IDLE = "SESSION_IDLE"
    SESSION_DORMANT = "SESSION_DORMANT"
    SESSION_ENDED = "SESSION_ENDED"
    COMPACTION_REQUESTED = "COMPACTION_REQUESTED"
    MODEL_LOADED = "MODEL_LOADED"
    MODEL_UNLOADED = "MODEL_UNLOADED"


DEFAULT_PRIORITY_MAP: dict[EventType, Priority] = {
    EventType.USER_INTERRUPT: Priority.P0_CRITICAL,
    EventType.USER_CANCEL: Priority.P0_CRITICAL,
    EventType.TEXT_INPUT: Priority.P1_USER,
    EventType.TRANSCRIPT_CHUNK: Priority.P1_USER,
    EventType.TRANSCRIPT_STABLE: Priority.P1_USER,
    EventType.SPEECH_START: Priority.P1_USER,
    EventType.SPEECH_END: Priority.P1_USER,
    EventType.CONFIRMATION_RESPONSE: Priority.P1_USER,
    EventType.TOOL_STARTED: Priority.P2_TASK_IO,
    EventType.TOOL_COMPLETED: Priority.P2_TASK_IO,
    EventType.TOOL_FAILED: Priority.P2_TASK_IO,
    EventType.ACTION_CANCELLED: Priority.P2_TASK_IO,
    EventType.CONFIRMATION_REQUIRED: Priority.P2_TASK_IO,
    EventType.APP_CHANGED: Priority.P3_ENV,
    EventType.WINDOW_CHANGED: Priority.P3_ENV,
    EventType.TAB_CHANGED: Priority.P3_ENV,
    EventType.UI_UPDATE: Priority.P3_ENV,
    EventType.PAGE_NAVIGATED: Priority.P3_ENV,
    EventType.SCREEN_CHANGED: Priority.P3_ENV,
    EventType.AGENT_TASK_STARTED: Priority.P4_BACKGROUND,
    EventType.AGENT_TASK_PROGRESS: Priority.P4_BACKGROUND,
    EventType.AGENT_TASK_COMPLETED: Priority.P4_BACKGROUND,
    EventType.AGENT_TASK_FAILED: Priority.P4_BACKGROUND,
    EventType.TRIGGER_FIRED: Priority.P4_BACKGROUND,
    EventType.SESSION_STARTED: Priority.P5_HOUSEKEEPING,
    EventType.SESSION_IDLE: Priority.P5_HOUSEKEEPING,
    EventType.SESSION_DORMANT: Priority.P5_HOUSEKEEPING,
    EventType.SESSION_ENDED: Priority.P5_HOUSEKEEPING,
    EventType.COMPACTION_REQUESTED: Priority.P5_HOUSEKEEPING,
    EventType.MODEL_LOADED: Priority.P5_HOUSEKEEPING,
    EventType.MODEL_UNLOADED: Priority.P5_HOUSEKEEPING,
}

COALESCIBLE_TYPES: frozenset[EventType] = frozenset(
    {
        EventType.TRANSCRIPT_PARTIAL,
        EventType.APP_CHANGED,
        EventType.WINDOW_CHANGED,
        EventType.TAB_CHANGED,
        EventType.UI_UPDATE,
        EventType.PAGE_NAVIGATED,
        EventType.SCREEN_CHANGED,
    }
)


@dataclass(slots=True)
class Event:
    type: EventType | str
    source: str
    session_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    priority: int | Priority | None = None
    task_id: str | None = None
    epoch: int = 0
    coalesce_key: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if isinstance(self.type, str) and self.type in EventType._value2member_map_:
            self.type = EventType(self.type)
        if self.priority is None:
            if isinstance(self.type, EventType):
                self.priority = int(DEFAULT_PRIORITY_MAP.get(self.type, Priority.P5_HOUSEKEEPING))
            else:
                self.priority = int(Priority.P5_HOUSEKEEPING)
        else:
            self.priority = int(self.priority)
