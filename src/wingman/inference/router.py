"""Intent and reasoning-mode router (Deterministic fast-path + laya-mlx)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol


class RouteOutcome(StrEnum):
    BYPASS_DETERMINISTIC = "BYPASS_DETERMINISTIC"
    DIRECT = "DIRECT"
    THINK = "THINK"


class DeterministicAction(StrEnum):
    STOP_CONTINUOUS = "STOP_CONTINUOUS"
    CANCEL_ACTIVE = "CANCEL_ACTIVE"
    PAUSE_SPEECH = "PAUSE_SPEECH"


_DETERMINISTIC_COMMANDS: dict[str, DeterministicAction] = {
    "stop": DeterministicAction.STOP_CONTINUOUS,
    "stop scrolling": DeterministicAction.STOP_CONTINUOUS,
    "okay stop": DeterministicAction.STOP_CONTINUOUS,
    "ok stop": DeterministicAction.STOP_CONTINUOUS,
    "halt": DeterministicAction.STOP_CONTINUOUS,
    "freeze": DeterministicAction.STOP_CONTINUOUS,
    "cancel": DeterministicAction.CANCEL_ACTIVE,
    "cancel that": DeterministicAction.CANCEL_ACTIVE,
    "abort": DeterministicAction.CANCEL_ACTIVE,
    "never mind": DeterministicAction.CANCEL_ACTIVE,
    "nevermind": DeterministicAction.CANCEL_ACTIVE,
    "shut up": DeterministicAction.PAUSE_SPEECH,
    "be quiet": DeterministicAction.PAUSE_SPEECH,
    "quiet": DeterministicAction.PAUSE_SPEECH,
    "pause": DeterministicAction.PAUSE_SPEECH,
}

DEFAULT_ROUTER_CRITERIA: dict[str, str] = {
    "DIRECT": "Simple command, single tool call, lookup, or casual conversation",
    "THINK": "Multi-step planning, ambiguous request, complex reasoning, or recovering from an error",
}
DEFAULT_ROUTER_INSTRUCTIONS = (
    "Choose whether the assistant should respond immediately (DIRECT) "
    "or think step-by-step first (THINK)."
)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    outcome: RouteOutcome
    latency_ms: float
    deterministic_action: DeterministicAction | None = None
    raw_label: str | None = None


class RouterBackend(Protocol):
    def invoke(self, text: str) -> str: ...


def match_deterministic_command(text: str) -> DeterministicAction | None:
    normalized = " ".join(text.lower().strip().rstrip(".!?,;").split())
    return _DETERMINISTIC_COMMANDS.get(normalized)


class ModeRouter:
    """Routes user input between deterministic bypass, DIRECT, and THINK via laya-mlx."""

    def __init__(
        self,
        *,
        model_id: str = "convaiinnovations/laya",
        enabled: bool = True,
        deterministic_fast_path: bool = True,
        backend: RouterBackend | None = None,
    ) -> None:
        self.model_id = model_id
        self.enabled = enabled
        self.deterministic_fast_path = deterministic_fast_path
        self._agent: Any = None
        self._router: RouterBackend | None = backend

    @property
    def is_loaded(self) -> bool:
        return self._router is not None

    def load(self) -> float:
        """Load laya-mlx weights and warm up one forward pass. Returns load ms."""
        if not self.enabled:
            return 0.0
        if self._router is not None:
            return 0.0

        import laya_mlx  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        self._agent = laya_mlx.load(self.model_id)
        self._router = laya_mlx.LayaRouter(
            criteria=DEFAULT_ROUTER_CRITERIA,
            instructions=DEFAULT_ROUTER_INSTRUCTIONS,
            agent=self._agent,
        )
        _ = self._router.invoke("warmup")
        return (time.perf_counter() - t0) * 1000.0

    def unload(self) -> None:
        self._router = None
        self._agent = None

    def route(self, text: str) -> RouteDecision:
        t0 = time.perf_counter()
        if self.deterministic_fast_path:
            action = match_deterministic_command(text)
            if action is not None:
                return RouteDecision(
                    outcome=RouteOutcome.BYPASS_DETERMINISTIC,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    deterministic_action=action,
                )

        if not self.enabled:
            return RouteDecision(
                outcome=RouteOutcome.DIRECT,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if self._router is None:
            self.load()

        assert self._router is not None
        label = str(self._router.invoke(text)).strip().upper()
        outcome = RouteOutcome.THINK if label == "THINK" else RouteOutcome.DIRECT
        return RouteDecision(
            outcome=outcome,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            raw_label=label,
        )
