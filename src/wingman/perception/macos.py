"""Default MacOSPlatformProvider combining AX, ScreenCapture, Apple Vision OCR, and CGEvent."""

from __future__ import annotations

import asyncio
from pathlib import Path

from .ax import AccessibilityInspector
from .ocr import recognize_text_apple_vision
from .platform import MouseButton, ScrollDir
from .screen import capture_screen_image
from .state import AccessibilitySnapshot, OcrSpan, ScreenRegion


def _has_quartz() -> bool:
    try:
        import Quartz  # type: ignore[import-not-found]  # noqa: F401
        return True
    except ImportError:
        return False


class DefaultMacOSPlatformProvider:
    """Portable macOS control provider (PyObjC when installed, built-in CLI/Swift fallbacks)."""

    def __init__(self) -> None:
        self.ax = AccessibilityInspector()

    async def observe_ax(self, *, max_elements: int = 40) -> AccessibilitySnapshot:
        return await self.ax.observe(max_elements=max_elements)

    async def ax_press(self, ref_id: int) -> bool:
        return await self.ax.press(ref_id)

    async def ax_set_value(self, ref_id: int, value: str) -> bool:
        return await self.ax.set_value(ref_id, value)

    async def capture_screen(self, output_path: Path, *, region: ScreenRegion | None = None) -> Path:
        return await capture_screen_image(output_path, region=region)

    async def ocr_image(self, image_path: Path) -> list[OcrSpan]:
        return await recognize_text_apple_vision(image_path)

    async def click_at(
        self,
        x: float,
        y: float,
        *,
        button: MouseButton = "left",
        double: bool = False,
    ) -> None:
        if _has_quartz():
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: self._quartz_click(x, y, button, double))
            return

        swift_cmd = (
            f"import CoreGraphics\n"
            f"let pt = CGPoint(x: {x}, y: {y})\n"
            f"let downType: CGEventType = {'.rightMouseDown' if button == 'right' else '.leftMouseDown'}\n"
            f"let upType: CGEventType = {'.rightMouseUp' if button == 'right' else '.leftMouseUp'}\n"
            f"let btn: CGMouseButton = {'.right' if button == 'right' else '.left'}\n"
            f"for i in 1...{2 if double else 1} {{\n"
            f"  let d = CGEvent(mouseEventSource: nil, mouseType: downType, mouseCursorPosition: pt, mouseButton: btn)\n"
            f"  d?.setIntegerValueField(.mouseEventClickState, value: Int64(i))\n"
            f"  d?.post(tap: .cghidEventTap)\n"
            f"  let u = CGEvent(mouseEventSource: nil, mouseType: upType, mouseCursorPosition: pt, mouseButton: btn)\n"
            f"  u?.setIntegerValueField(.mouseEventClickState, value: Int64(i))\n"
            f"  u?.post(tap: .cghidEventTap)\n"
            f"}}"
        )
        proc = await asyncio.create_subprocess_exec(
            "swift",
            "-",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(input=swift_cmd.encode("utf-8")), timeout=10.0)

    async def type_text(self, text: str) -> None:
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        proc = await asyncio.create_subprocess_exec(
            "osascript",
            "-e",
            f'tell application "System Events" to keystroke "{escaped}"',
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=5.0)

    async def keypress(self, keys: str) -> None:
        # Supports simple key names or modifiers like "cmd+c" via System Events.
        parts = [p.strip().lower() for p in keys.split("+") if p.strip()]
        if not parts:
            return
        key = parts[-1]
        mod_map = {
            "cmd": "command down",
            "command": "command down",
            "shift": "shift down",
            "opt": "option down",
            "option": "option down",
            "alt": "option down",
            "ctrl": "control down",
            "control": "control down",
        }
        mods = [mod_map[m] for m in parts[:-1] if m in mod_map]
        using = f" using {{{', '.join(mods)}}}" if mods else ""
        special_codes = {"return": 36, "enter": 36, "escape": 53, "esc": 53, "tab": 48, "space": 49}
        if key in special_codes:
            stmt = f'tell application "System Events" to key code {special_codes[key]}{using}'
        else:
            safe = key.replace('"', '\\"')
            stmt = f'tell application "System Events" to keystroke "{safe}"{using}'
        proc = await asyncio.create_subprocess_exec(
            "osascript",
            "-e",
            stmt,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=5.0)

    async def scroll(self, direction: ScrollDir, amount: int = 5) -> None:
        dy = -amount if direction == "down" else (amount if direction == "up" else 0)
        dx = -amount if direction == "right" else (amount if direction == "left" else 0)
        if _has_quartz():
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: self._quartz_scroll(dx, dy))
            return

        swift_cmd = (
            "import CoreGraphics\n"
            f"let ev = CGEvent(scrollWheelEvent2Source: nil, units: .line, wheelCount: 2, wheel1: {dy}, wheel2: {dx}, wheel3: 0)\n"
            "ev?.post(tap: .cghidEventTap)\n"
        )
        proc = await asyncio.create_subprocess_exec(
            "swift",
            "-",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(input=swift_cmd.encode("utf-8")), timeout=10.0)

    @staticmethod
    def _quartz_click(x: float, y: float, button: MouseButton, double: bool) -> None:
        import Quartz  # type: ignore[import-not-found]

        pt = (x, y)
        down = Quartz.kCGEventRightMouseDown if button == "right" else Quartz.kCGEventLeftMouseDown
        up = Quartz.kCGEventRightMouseUp if button == "right" else Quartz.kCGEventLeftMouseUp
        btn = Quartz.kCGMouseButtonRight if button == "right" else Quartz.kCGMouseButtonLeft
        for i in range(1, 3 if double else 2):
            ev_d = Quartz.CGEventCreateMouseEvent(None, down, pt, btn)
            Quartz.CGEventSetIntegerValueField(ev_d, Quartz.kCGMouseEventClickState, i)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_d)
            ev_u = Quartz.CGEventCreateMouseEvent(None, up, pt, btn)
            Quartz.CGEventSetIntegerValueField(ev_u, Quartz.kCGMouseEventClickState, i)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_u)

    @staticmethod
    def _quartz_scroll(dx: int, dy: int) -> None:
        import Quartz  # type: ignore[import-not-found]

        ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, dy, dx)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
