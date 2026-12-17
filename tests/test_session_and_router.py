from wingman.inference.router import DeterministicAction, ModeRouter, RouteOutcome
from wingman.runtime.session import ResidencyState, Session, is_goodbye_utterance


def test_session_lifecycle_and_epoch_fencing() -> None:
    s = Session(idle_unload_seconds=600)
    assert s.state == ResidencyState.DORMANT
    s.activate()
    assert s.state == ResidencyState.ACTIVE
    epoch0 = s.generation_epoch

    assert s.bump_epoch() == epoch0 + 1
    assert not s.is_epoch_current(epoch0)
    assert s.is_epoch_current(epoch0 + 1)

    s.mark_idle()
    assert s.state == ResidencyState.IDLE
    assert not s.should_unload_for_inactivity(now=s.last_activity_at + 100)
    assert s.should_unload_for_inactivity(now=s.last_activity_at + 601)

    s.enter_dormant()
    assert s.state == ResidencyState.DORMANT
    assert is_goodbye_utterance("Goodbye Wingman!")
    assert not is_goodbye_utterance("Open Google Classroom")


class _StubBackend:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def invoke(self, text: str) -> str:
        return self.mapping.get(text, "DIRECT")


def test_mode_router_deterministic_bypass_and_think() -> None:
    router = ModeRouter(
        backend=_StubBackend(
            {
                "Open Classroom": "DIRECT",
                "Why did that click fail?": "THINK",
            }
        )
    )
    stop = router.route("Okay stop!")
    assert stop.outcome == RouteOutcome.BYPASS_DETERMINISTIC
    assert stop.deterministic_action == DeterministicAction.STOP_CONTINUOUS

    direct = router.route("Open Classroom")
    assert direct.outcome == RouteOutcome.DIRECT

    think = router.route("Why did that click fail?")
    assert think.outcome == RouteOutcome.THINK

    # Phrases containing "stop" inside a sentence must NOT bypass
    sentence = router.route("Why did the server stop responding?")
    assert sentence.outcome == RouteOutcome.DIRECT
