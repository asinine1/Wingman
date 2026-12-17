"""BrowserBackend protocol, semantic page observation, and concrete backends."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx

from wingman.tools.mcp_client import McpClientManager

ScrollDirection = Literal["up", "down", "left", "right"]


@dataclass(frozen=True, slots=True)
class BrowserElement:
    ref_id: int
    role: str
    label: str
    selector: str | None = None
    href: str | None = None


@dataclass(slots=True)
class BrowserObservation:
    app_name: str
    title: str
    url: str
    tab_id: str
    state_rev: int
    elements: list[BrowserElement] = field(default_factory=list)

    def to_compact_text(self, max_elements: int = 40) -> str:
        lines = [
            f"APP: {self.app_name}",
            f"PAGE: {self.title or self.url} (tab={self.tab_id}, rev={self.state_rev})",
            f"URL: {self.url}",
            "VISIBLE:",
        ]
        for el in self.elements[:max_elements]:
            label = el.label.replace("\n", " ").strip()[:80]
            lines.append(f'  [{el.ref_id}] {el.role} "{label}"')
        if len(self.elements) > max_elements:
            lines.append(f"  ... ({len(self.elements) - max_elements} more elements)")
        return "\n".join(lines)


class BrowserBackend(Protocol):
    name: str

    async def observe(self, scope: str | None = None) -> BrowserObservation: ...
    async def navigate(self, url: str) -> BrowserObservation: ...
    async def click(self, element_id: int) -> BrowserObservation: ...
    async def type_text(self, element_id: int, text: str) -> BrowserObservation: ...
    async def scroll(self, direction: ScrollDirection, amount: int = 400) -> BrowserObservation: ...
    async def keypress(self, keys: str) -> BrowserObservation: ...
    async def tabs(self) -> list[dict[str, Any]]: ...
    async def switch_tab(self, tab_id: str) -> BrowserObservation: ...
    async def close(self) -> None: ...


class ShoulderBrowserBackend:
    """Lightweight HTTP-based Shoulder browser backend."""

    name = "shoulder"

    def __init__(self, base_url: str = "http://127.0.0.1:9223", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout)
        self._rev = 0

    async def _post(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = await self._client.post(f"{self.base_url}{path}", json=payload or {})
        resp.raise_for_status()
        return resp.json()

    def _to_observation(self, data: dict[str, Any]) -> BrowserObservation:
        self._rev += 1
        elements = [
            BrowserElement(
                ref_id=int(item.get("id", idx + 1)),
                role=str(item.get("role", "element")),
                label=str(item.get("label", item.get("text", ""))),
                href=item.get("href"),
            )
            for idx, item in enumerate(data.get("elements", []))
        ]
        return BrowserObservation(
            app_name=str(data.get("app", "Browser")),
            title=str(data.get("title", "")),
            url=str(data.get("url", "")),
            tab_id=str(data.get("tab_id", "active")),
            state_rev=int(data.get("state_rev", self._rev)),
            elements=elements,
        )

    async def observe(self, scope: str | None = None) -> BrowserObservation:
        return self._to_observation(await self._post("/observe", {"scope": scope}))

    async def navigate(self, url: str) -> BrowserObservation:
        return self._to_observation(await self._post("/navigate", {"url": url}))

    async def click(self, element_id: int) -> BrowserObservation:
        return self._to_observation(await self._post("/click", {"element_id": element_id}))

    async def type_text(self, element_id: int, text: str) -> BrowserObservation:
        return self._to_observation(await self._post("/type", {"element_id": element_id, "text": text}))

    async def scroll(self, direction: ScrollDirection, amount: int = 400) -> BrowserObservation:
        return self._to_observation(await self._post("/scroll", {"direction": direction, "amount": amount}))

    async def keypress(self, keys: str) -> BrowserObservation:
        return self._to_observation(await self._post("/keypress", {"keys": keys}))

    async def tabs(self) -> list[dict[str, Any]]:
        resp = await self._client.get(f"{self.base_url}/tabs")
        resp.raise_for_status()
        return list(resp.json().get("tabs", []))

    async def switch_tab(self, tab_id: str) -> BrowserObservation:
        return self._to_observation(await self._post("/switch_tab", {"tab_id": tab_id}))

    async def close(self) -> None:
        await self._client.aclose()


class McpBrowserBackend:
    """Adapter wrapping a configured Browser MCP server behind BrowserBackend."""

    name = "browser_mcp"

    def __init__(self, mcp: McpClientManager, server_name: str = "browser") -> None:
        self.mcp = mcp
        self.server_name = server_name
        self._rev = 0

    def _parse_mcp_obs(self, raw: Any) -> BrowserObservation:
        self._rev += 1
        content = (raw or {}).get("content", [])
        text = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
        try:
            data = json.loads(text) if text.strip().startswith("{") else {}
        except json.JSONDecodeError:
            data = {}
        elements = [
            BrowserElement(
                ref_id=int(item.get("id", idx + 1)),
                role=str(item.get("role", "element")),
                label=str(item.get("label", "")),
            )
            for idx, item in enumerate(data.get("elements", []))
        ]
        return BrowserObservation(
            app_name=str(data.get("app", "Browser")),
            title=str(data.get("title", text[:120])),
            url=str(data.get("url", "")),
            tab_id=str(data.get("tab_id", "active")),
            state_rev=self._rev,
            elements=elements,
        )

    async def observe(self, scope: str | None = None) -> BrowserObservation:
        return self._parse_mcp_obs(await self.mcp.call_tool(self.server_name, "observe", {"scope": scope}))

    async def navigate(self, url: str) -> BrowserObservation:
        return self._parse_mcp_obs(await self.mcp.call_tool(self.server_name, "navigate", {"url": url}))

    async def click(self, element_id: int) -> BrowserObservation:
        return self._parse_mcp_obs(await self.mcp.call_tool(self.server_name, "click", {"element_id": element_id}))

    async def type_text(self, element_id: int, text: str) -> BrowserObservation:
        return self._parse_mcp_obs(
            await self.mcp.call_tool(self.server_name, "type", {"element_id": element_id, "text": text})
        )

    async def scroll(self, direction: ScrollDirection, amount: int = 400) -> BrowserObservation:
        return self._parse_mcp_obs(
            await self.mcp.call_tool(self.server_name, "scroll", {"direction": direction, "amount": amount})
        )

    async def keypress(self, keys: str) -> BrowserObservation:
        return self._parse_mcp_obs(await self.mcp.call_tool(self.server_name, "keypress", {"keys": keys}))

    async def tabs(self) -> list[dict[str, Any]]:
        raw = await self.mcp.call_tool(self.server_name, "tabs", {})
        return list((raw or {}).get("tabs", []))

    async def switch_tab(self, tab_id: str) -> BrowserObservation:
        return self._parse_mcp_obs(await self.mcp.call_tool(self.server_name, "switch_tab", {"tab_id": tab_id}))

    async def close(self) -> None:
        return None


_EXTRACT_ELEMENTS_JS = """
(() => {
  const nodes = Array.from(document.querySelectorAll('a,button,input,textarea,select,[role="button"],[role="link"]'));
  const visible = [];
  let idx = 1;
  for (const el of nodes) {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) continue;
    if (rect.bottom < 0 || rect.top > window.innerHeight) continue;
    const role = el.getAttribute('role') || el.tagName.toLowerCase();
    const label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.value || '').trim();
    if (!label && role !== 'input' && role !== 'textarea') continue;
    el.setAttribute('data-wingman-ref', String(idx));
    visible.push({id: idx, role, label: label.slice(0, 80), href: el.href || null});
    idx += 1;
    if (visible.length >= 40) break;
  }
  return JSON.stringify({title: document.title, url: location.href, elements: visible});
})()
"""


class AppleScriptBrowserBackend:
    """Zero-dependency macOS Chrome/Safari backend via osascript."""

    name = "applescript"

    def __init__(self, browser_app: str = "Google Chrome") -> None:
        self.browser_app = browser_app
        self._rev = 0

    async def _osascript(self, script: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            "osascript",
            "-e",
            script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10.0)
        if proc.returncode != 0:
            raise RuntimeError(stderr.decode("utf-8", errors="replace").strip() or "osascript failed")
        return stdout.decode("utf-8", errors="replace").strip()

    async def _exec_js(self, js: str) -> str:
        escaped = js.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        if "Safari" in self.browser_app:
            script = f'tell application "{self.browser_app}" to do JavaScript "{escaped}" in front document'
        else:
            script = f'tell application "{self.browser_app}" to execute front window\'s active tab javascript "{escaped}"'
        return await self._osascript(script)

    async def observe(self, scope: str | None = None) -> BrowserObservation:
        self._rev += 1
        raw = await self._exec_js(_EXTRACT_ELEMENTS_JS)
        data = json.loads(raw) if raw else {}
        elements = [
            BrowserElement(
                ref_id=int(item["id"]),
                role=str(item["role"]),
                label=str(item["label"]),
                href=item.get("href"),
            )
            for item in data.get("elements", [])
        ]
        return BrowserObservation(
            app_name=self.browser_app,
            title=str(data.get("title", "")),
            url=str(data.get("url", "")),
            tab_id="active",
            state_rev=self._rev,
            elements=elements,
        )

    async def navigate(self, url: str) -> BrowserObservation:
        safe_url = url.replace('"', '\\"')
        if "Safari" in self.browser_app:
            script = f'tell application "{self.browser_app}" to set URL of front document to "{safe_url}"'
        else:
            script = f'tell application "{self.browser_app}" to set URL of active tab of front window to "{safe_url}"'
        await self._osascript(script)
        await asyncio.sleep(0.35)
        return await self.observe()

    async def click(self, element_id: int) -> BrowserObservation:
        await self._exec_js(
            f"(() => {{ const el = document.querySelector('[data-wingman-ref=\"{element_id}\"]'); if (!el) throw new Error('missing'); el.click(); }})()"
        )
        await asyncio.sleep(0.15)
        return await self.observe()

    async def type_text(self, element_id: int, text: str) -> BrowserObservation:
        safe = json.dumps(text)
        await self._exec_js(
            f"(() => {{ const el = document.querySelector('[data-wingman-ref=\"{element_id}\"]'); if (!el) throw new Error('missing'); el.focus(); el.value = {safe}; el.dispatchEvent(new Event('input', {{bubbles: true}})); }})()"
        )
        return await self.observe()

    async def scroll(self, direction: ScrollDirection, amount: int = 400) -> BrowserObservation:
        dx = amount if direction == "right" else (-amount if direction == "left" else 0)
        dy = amount if direction == "down" else (-amount if direction == "up" else 0)
        await self._exec_js(f"window.scrollBy({dx}, {dy})")
        return await self.observe()

    async def keypress(self, keys: str) -> BrowserObservation:
        safe = keys.replace('"', '\\"')
        await self._osascript(f'tell application "System Events" to keystroke "{safe}"')
        return await self.observe()

    async def tabs(self) -> list[dict[str, Any]]:
        if "Safari" in self.browser_app:
            script = f'tell application "{self.browser_app}" to get {{name, URL}} of every tab of front window'
        else:
            script = f'tell application "{self.browser_app}" to get title of every tab of front window'
        out = await self._osascript(script)
        return [{"id": str(i + 1), "title": t.strip()} for i, t in enumerate(out.split(",")) if t.strip()]

    async def switch_tab(self, tab_id: str) -> BrowserObservation:
        idx = int(tab_id)
        if "Safari" in self.browser_app:
            script = f'tell application "{self.browser_app}" to set current tab of front window to tab {idx} of front window'
        else:
            script = f'tell application "{self.browser_app}" to set active tab index of front window to {idx}'
        await self._osascript(script)
        return await self.observe()

    async def close(self) -> None:
        return None
