"""macOS Accessibility (AXUIElement via PyObjC with System Events osascript fallback)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from .state import AccessibilitySnapshot, UiElement

_INTERACTIVE_ROLES = frozenset(
    {
        "AXButton",
        "AXLink",
        "AXTextField",
        "AXTextArea",
        "AXSearchField",
        "AXCheckBox",
        "AXRadioButton",
        "AXPopUpButton",
        "AXMenuItem",
        "AXTab",
        "AXStaticText",
    }
)


def _has_pyobjc_ax() -> bool:
    try:
        import AppKit  # type: ignore[import-not-found]  # noqa: F401
        import ApplicationServices  # type: ignore[import-not-found]  # noqa: F401
        return True
    except ImportError:
        return False


class AccessibilityInspector:
    """Reads focused app/window interactive elements and runs semantic AX actions."""

    def __init__(self) -> None:
        self._ax_refs: dict[int, Any] = {}
        self._rev = 0

    async def observe(self, *, max_elements: int = 40) -> AccessibilitySnapshot:
        if _has_pyobjc_ax():
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, lambda: self._observe_pyobjc(max_elements))
        return await self._observe_osascript(max_elements)

    async def press(self, ref_id: int) -> bool:
        el = self._ax_refs.get(ref_id)
        if el is not None and _has_pyobjc_ax():
            from ApplicationServices import AXUIElementPerformAction  # type: ignore[import-not-found]

            err = AXUIElementPerformAction(el, "AXPress")
            return err == 0
        return False

    async def set_value(self, ref_id: int, value: str) -> bool:
        el = self._ax_refs.get(ref_id)
        if el is not None and _has_pyobjc_ax():
            from ApplicationServices import AXUIElementSetAttributeValue  # type: ignore[import-not-found]

            err = AXUIElementSetAttributeValue(el, "AXValue", value)
            return err == 0
        return False

    def _observe_pyobjc(self, max_elements: int) -> AccessibilitySnapshot:
        from AppKit import NSWorkspace  # type: ignore[import-not-found]
        from ApplicationServices import (  # type: ignore[import-not-found]
            AXUIElementCopyAttributeValue,
            AXUIElementCreateApplication,
        )

        self._rev += 1
        self._ax_refs.clear()
        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        app_name = str(front.localizedName() or "Unknown") if front else "Unknown"
        pid = int(front.processIdentifier()) if front else 0
        if not pid:
            return AccessibilitySnapshot(app_name=app_name, window_title="", state_rev=self._rev)

        app_el = AXUIElementCreateApplication(pid)
        _, win = AXUIElementCopyAttributeValue(app_el, "AXFocusedWindow", None)
        win_title = ""
        if win is not None:
            _, t = AXUIElementCopyAttributeValue(win, "AXTitle", None)
            win_title = str(t or "")

        elements: list[UiElement] = []
        root = win or app_el
        queue = [(root, 0)]
        while queue and len(elements) < max_elements:
            node, depth = queue.pop(0)
            if depth > 6:
                continue
            _, role = AXUIElementCopyAttributeValue(node, "AXRole", None)
            role_s = str(role or "")
            if role_s in _INTERACTIVE_ROLES:
                _, title = AXUIElementCopyAttributeValue(node, "AXTitle", None)
                _, desc = AXUIElementCopyAttributeValue(node, "AXDescription", None)
                _, val = AXUIElementCopyAttributeValue(node, "AXValue", None)
                label = str(title or desc or val or "").strip()
                if label or role_s in ("AXTextField", "AXTextArea", "AXSearchField"):
                    ref_id = len(elements) + 1
                    self._ax_refs[ref_id] = node
                    elements.append(
                        UiElement(
                            ref_id=ref_id,
                            role=role_s,
                            label=label[:80],
                            value=str(val)[:80] if val is not None else None,
                        )
                    )
            _, children = AXUIElementCopyAttributeValue(node, "AXChildren", None)
            if children:
                for child in list(children)[:60]:
                    queue.append((child, depth + 1))

        return AccessibilitySnapshot(
            app_name=app_name,
            window_title=win_title,
            state_rev=self._rev,
            elements=elements,
        )

    async def _observe_osascript(self, max_elements: int) -> AccessibilitySnapshot:
        self._rev += 1
        self._ax_refs.clear()
        jxa = f"""
        const se = Application('System Events');
        const proc = se.processes.whose({{frontmost: true}})[0];
        const appName = proc.name();
        let winTitle = '';
        const out = [];
        try {{
          const win = proc.windows[0];
          winTitle = win.name() || '';
          const elems = win.entireContents();
          const limit = Math.min(elems.length, 180);
          for (let i = 0; i < limit && out.length < {max_elements}; i++) {{
            const e = elems[i];
            const role = e.role();
            if (!['AXButton','AXLink','AXTextField','AXTextArea','AXCheckBox','AXMenuItem','AXPopUpButton'].includes(role)) continue;
            const label = (e.title() || e.description() || e.value() || '').toString().trim();
            if (!label && role !== 'AXTextField' && role !== 'AXTextArea') continue;
            let pos = [0, 0], sz = [0, 0];
            try {{ pos = e.position(); sz = e.size(); }} catch (_) {{}}
            out.push({{id: out.length + 1, role, label: label.slice(0, 80), x: pos[0], y: pos[1], w: sz[0], h: sz[1]}});
          }}
        }} catch (_) {{}}
        JSON.stringify({{app: appName, window: winTitle, elements: out}});
        """
        proc = await asyncio.create_subprocess_exec(
            "osascript",
            "-l",
            "JavaScript",
            "-e",
            jxa,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        raw = stdout.decode("utf-8", errors="replace").strip()
        if not raw.startswith("{"):
            return AccessibilitySnapshot(app_name="Unknown", window_title="", state_rev=self._rev)
        data = json.loads(raw)
        elements = [
            UiElement(
                ref_id=int(item["id"]),
                role=str(item["role"]),
                label=str(item["label"]),
                x=float(item.get("x", 0)),
                y=float(item.get("y", 0)),
                width=float(item.get("w", 0)),
                height=float(item.get("h", 0)),
            )
            for item in data.get("elements", [])
        ]
        return AccessibilitySnapshot(
            app_name=str(data.get("app", "Unknown")),
            window_title=str(data.get("window", "")),
            state_rev=self._rev,
            elements=elements,
        )
