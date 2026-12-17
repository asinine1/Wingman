import pytest

from wingman.runtime.bus import EventBus
from wingman.runtime.events import Event, EventType, Priority


@pytest.mark.asyncio
async def test_priority_ordering_and_fifo_tiebreak() -> None:
    bus = EventBus()
    await bus.publish(Event(type=EventType.AGENT_TASK_COMPLETED, source="autopilot", session_id="s1"))
    await bus.publish(Event(type=EventType.TEXT_INPUT, source="cabin", session_id="s1", payload={"text": "first"}))
    await bus.publish(Event(type=EventType.TEXT_INPUT, source="cabin", session_id="s1", payload={"text": "second"}))
    await bus.publish(Event(type=EventType.USER_INTERRUPT, source="cabin", session_id="s1"))

    e0 = await bus.get()
    e1 = await bus.get()
    e2 = await bus.get()
    e3 = await bus.get()

    assert e0.type == EventType.USER_INTERRUPT
    assert e0.priority == Priority.P0_CRITICAL
    assert e1.payload["text"] == "first"
    assert e2.payload["text"] == "second"
    assert e3.type == EventType.AGENT_TASK_COMPLETED


@pytest.mark.asyncio
async def test_p3_environmental_coalescing() -> None:
    bus = EventBus()
    await bus.publish(
        Event(type=EventType.UI_UPDATE, source="browser", session_id="s1", payload={"scope": "tab:1", "rev": 1})
    )
    await bus.publish(
        Event(type=EventType.UI_UPDATE, source="browser", session_id="s1", payload={"scope": "tab:1", "rev": 2})
    )
    await bus.publish(
        Event(type=EventType.UI_UPDATE, source="browser", session_id="s1", payload={"scope": "tab:2", "rev": 1})
    )

    assert bus.qsize == 2
    first = await bus.get()
    second = await bus.get()
    assert first.payload == {"scope": "tab:1", "rev": 2}
    assert second.payload == {"scope": "tab:2", "rev": 1}
