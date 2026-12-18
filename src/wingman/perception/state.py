"""External EnvironmentalState tracking and compact semantic diffs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class UiElement:
    ref_id: int
    role: str
    label: str
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0
    value: str | None = None

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def key(self) -> tuple[str, str]:
        return (self.role, self.label)


@dataclass(frozen=True, slots=True)
class OcrSpan:
    text: str
    x: float
    y: float
    width: float
    height: float
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)


@dataclass(frozen=True, slots=True)
class ScreenRegion:
    x: int
    y: int
    width: int
    height: int


@dataclass(slots=True)
class AccessibilitySnapshot:
    app_name: str
    window_title: str
    state_rev: int
    elements: list[UiElement] = field(default_factory=list)
    selected_text: str = ""

    def find(self, ref_id: int) -> UiElement | None:
        for el in self.elements:
            if el.ref_id == ref_id:
                return el
        return None

    def to_compact_text(self, max_elements: int = 40) -> str:
        lines = [
            f"APP: {self.app_name}",
            f"WINDOW: {self.window_title or '(untitled)'} (rev={self.state_rev})",
        ]
        if self.selected_text:
            lines.append(f"SELECTION: {self.selected_text[:120]!r}")
        lines.append("VISIBLE:")
        for el in self.elements[:max_elements]:
            label = el.label.replace("\n", " ").strip()[:80]
            lines.append(f'  [{el.ref_id}] {el.role} "{label}"')
        if len(self.elements) > max_elements:
            lines.append(f"  ... ({len(self.elements) - max_elements} more)")
        return "\n".join(lines)


@dataclass(slots=True)
class StateDiff:
    app_changed: bool
    window_changed: bool
    added: list[UiElement] = field(default_factory=list)
    removed: list[UiElement] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (self.app_changed or self.window_changed or self.added or self.removed)

    def to_compact_text(self, app_name: str, window_title: str) -> str:
        lines = [f"UI_UPDATE\nPAGE: {app_name} / {window_title}"]
        if self.added:
            lines.append("ADDED:")
            for el in self.added[:15]:
                lines.append(f'  [{el.ref_id}] {el.role} "{el.label[:80]}"')
        if self.removed:
            lines.append("REMOVED:")
            for el in self.removed[:15]:
                lines.append(f'  [{el.ref_id}] {el.role} "{el.label[:80]}"')
        return "\n".join(lines)


class EnvironmentalState:
    """Maintains external UI/window state and computes minimal diffs for LFM3."""

    def __init__(self) -> None:
        self.rev: int = 0
        self.current: AccessibilitySnapshot | None = None

    def update(self, snapshot: AccessibilitySnapshot) -> StateDiff:
        self.rev = max(self.rev + 1, snapshot.state_rev)
        snapshot.state_rev = self.rev
        prev = self.current
        self.current = snapshot

        if prev is None:
            return StateDiff(
                app_changed=True,
                window_changed=True,
                added=list(snapshot.elements),
            )

        prev_keys = {el.key(): el for el in prev.elements}
        curr_keys = {el.key(): el for el in snapshot.elements}
        added = [el for k, el in curr_keys.items() if k not in prev_keys]
        removed = [el for k, el in prev_keys.items() if k not in curr_keys]
        return StateDiff(
            app_changed=(prev.app_name != snapshot.app_name),
            window_changed=(prev.window_title != snapshot.window_title),
            added=added,
            removed=removed,
        )
