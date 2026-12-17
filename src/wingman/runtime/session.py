"""Session lifecycle state machine and epoch fencing."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum


class ResidencyState(StrEnum):
    ACTIVE = "ACTIVE"
    IDLE = "IDLE"
    DORMANT = "DORMANT"


GOODBYE_PHRASES: frozenset[str] = frozenset(
    {
        "goodbye",
        "bye",
        "bye wingman",
        "goodbye wingman",
        "goodnight",
        "go to sleep",
        "sleep",
        "exit",
        "quit",
    }
)


def is_goodbye_utterance(text: str) -> bool:
    normalized = " ".join(text.lower().strip().rstrip(".!?").split())
    return normalized in GOODBYE_PHRASES


@dataclass(slots=True)
class Session:
    """Tracks interactive session residency, epochs, and inactivity."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: ResidencyState = ResidencyState.DORMANT
    generation_epoch: int = 0
    active_task_id: str | None = None
    last_activity_at: float = field(default_factory=time.monotonic)
    idle_unload_seconds: int = 600

    def activate(self) -> None:
        self.state = ResidencyState.ACTIVE
        self.touch()

    def mark_idle(self) -> None:
        if self.state == ResidencyState.ACTIVE:
            self.state = ResidencyState.IDLE

    def enter_dormant(self) -> None:
        self.state = ResidencyState.DORMANT
        self.active_task_id = None
        self.bump_epoch()

    def touch(self) -> None:
        self.last_activity_at = time.monotonic()
        if self.state == ResidencyState.IDLE:
            self.state = ResidencyState.ACTIVE

    def bump_epoch(self) -> int:
        self.generation_epoch += 1
        return self.generation_epoch

    def is_epoch_current(self, epoch: int) -> bool:
        return epoch == self.generation_epoch

    def should_unload_for_inactivity(self, now: float | None = None) -> bool:
        if self.state == ResidencyState.DORMANT or self.idle_unload_seconds <= 0:
            return False
        current = time.monotonic() if now is None else now
        return (current - self.last_activity_at) >= self.idle_unload_seconds
