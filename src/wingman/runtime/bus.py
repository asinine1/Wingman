"""Priority-aware asynchronous EventBus with P3 coalescing."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from .events import COALESCIBLE_TYPES, Event, EventType, Priority

EventListener = Callable[[Event], Awaitable[None] | None]


@dataclass(order=True, slots=True)
class _QueueItem:
    priority: int
    seq: int
    event: Event = field(compare=False)
    cancelled: bool = field(default=False, compare=False)


class EventBus:
    """Central priority queue preventing background floods from starving user input."""

    def __init__(self, maxsize: int = 0) -> None:
        self._queue: asyncio.PriorityQueue[_QueueItem] = asyncio.PriorityQueue(maxsize=maxsize)
        self._seq = itertools.count()
        self._pending_coalesce: dict[tuple[str, str], _QueueItem] = {}
        self._listeners: list[EventListener] = []
        self._active_size = 0

    @property
    def qsize(self) -> int:
        return self._active_size

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return _unsubscribe

    async def publish(self, event: Event) -> None:
        """Enqueue an event, coalescing redundant environmental updates when queued."""
        coalesce_id = self._resolve_coalesce_key(event)
        if coalesce_id is not None:
            existing = self._pending_coalesce.get(coalesce_id)
            if existing is not None and not existing.cancelled:
                existing.cancelled = True
                self._active_size = max(0, self._active_size - 1)

        item = _QueueItem(priority=int(event.priority or 0), seq=next(self._seq), event=event)
        if coalesce_id is not None:
            self._pending_coalesce[coalesce_id] = item
        self._active_size += 1
        await self._queue.put(item)
        await self._notify_listeners(event)

    def publish_nowait(self, event: Event) -> None:
        """Non-blocking publish for thread-safe or synchronous emitters."""
        coalesce_id = self._resolve_coalesce_key(event)
        if coalesce_id is not None:
            existing = self._pending_coalesce.get(coalesce_id)
            if existing is not None and not existing.cancelled:
                existing.cancelled = True
                self._active_size = max(0, self._active_size - 1)

        item = _QueueItem(priority=int(event.priority or 0), seq=next(self._seq), event=event)
        if coalesce_id is not None:
            self._pending_coalesce[coalesce_id] = item
        self._active_size += 1
        self._queue.put_nowait(item)

    async def get(self) -> Event:
        """Pop the highest-priority non-cancelled event."""
        while True:
            item = await self._queue.get()
            if item.cancelled:
                continue
            self._active_size = max(0, self._active_size - 1)
            coalesce_id = self._resolve_coalesce_key(item.event)
            if coalesce_id is not None and self._pending_coalesce.get(coalesce_id) is item:
                self._pending_coalesce.pop(coalesce_id, None)
            return item.event

    def get_nowait(self) -> Event | None:
        """Non-blocking pop of the highest-priority non-cancelled event, if available."""
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return None
            if item.cancelled:
                continue
            self._active_size = max(0, self._active_size - 1)
            coalesce_id = self._resolve_coalesce_key(item.event)
            if coalesce_id is not None and self._pending_coalesce.get(coalesce_id) is item:
                self._pending_coalesce.pop(coalesce_id, None)
            return item.event
        return None

    def has_priority_at_or_above(self, max_priority: Priority | int) -> bool:
        """Peek whether any uncancelled queued event is at or above max_priority."""
        target = int(max_priority)
        for item in self._queue._queue:  # noqa: SLF001 - O(n) peek for rare priority checks
            if not item.cancelled and item.priority <= target:
                return True
        return False

    async def _notify_listeners(self, event: Event) -> None:
        for listener in list(self._listeners):
            res = listener(event)
            if res is not None:
                await res

    @staticmethod
    def _resolve_coalesce_key(event: Event) -> tuple[str, str] | None:
        if event.coalesce_key is not None:
            return (str(event.type), event.coalesce_key)
        if isinstance(event.type, EventType) and event.type in COALESCIBLE_TYPES:
            scope = str(event.payload.get("scope", event.source))
            return (str(event.type), scope)
        return None
