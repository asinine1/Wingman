from pathlib import Path
from typing import Any

import httpx
import pytest

from wingman.agents.adapter import AgentCapabilities, NormalizedAgentResult, TaskSpec, TaskState
from wingman.agents.claude import ClaudeCodeAdapter
from wingman.agents.codex import CodexAdapter
from wingman.config import WingmanPaths
from wingman.memory.blackbox import BlackBoxLogger
from wingman.memory.keychain import InMemorySecretBackend, KeychainStore
from wingman.memory.store import MemoryStore
from wingman.runtime.bus import EventBus
from wingman.runtime.session import Session
from wingman.runtime.supervisor import AutopilotSupervisor
from wingman.skills.browser.backend import (
    BrowserElement,
    BrowserObservation,
    McpBrowserBackend,
    ShoulderBrowserBackend,
)
from wingman.skills.browser.skill import set_browser_backend
from wingman.tools.base import AccountRegistry, ExecutionContext
from wingman.tools.executor import ActionExecutor
from wingman.tools.mcp_client import McpClientManager
from wingman.tools.registry import HangarRegistry


class _FakeBrowserBackend:
    name = "fake"

    def __init__(self) -> None:
        self.rev = 0
        self.url = "https://classroom.google.com"

    async def observe(self, scope: str | None = None) -> BrowserObservation:
        self.rev += 1
        return BrowserObservation(
            app_name="Google Chrome",
            title="Google Classroom",
            url=self.url,
            tab_id="1",
            state_rev=self.rev,
            elements=[
                BrowserElement(ref_id=21, role="button", label="To-do"),
                BrowserElement(ref_id=22, role="link", label="Calculus III"),
            ],
        )

    async def navigate(self, url: str) -> BrowserObservation:
        self.url = url
        return await self.observe()

    async def click(self, element_id: int) -> BrowserObservation:
        return await self.observe()

    async def type_text(self, element_id: int, text: str) -> BrowserObservation:
        return await self.observe()

    async def scroll(self, direction: str, amount: int = 400) -> BrowserObservation:
        return await self.observe()

    async def keypress(self, keys: str) -> BrowserObservation:
        return await self.observe()

    async def tabs(self) -> list[dict[str, Any]]:
        return [{"id": "1", "title": "Google Classroom"}]

    async def switch_tab(self, tab_id: str) -> BrowserObservation:
        return await self.observe()

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_browser_skill_updates_env_rev_and_rejects_stale_click(tmp_path: Path) -> None:
    paths = WingmanPaths.from_home(tmp_path)
    paths.ensure_directories()
    bb = BlackBoxLogger.from_paths(paths)
    registry = HangarRegistry()
    registry.discover_directory(Path(__file__).resolve().parents[1] / "src" / "wingman" / "skills")
    registry.activate_skill("browser")

    fake = _FakeBrowserBackend()
    set_browser_backend(fake)
    ctx = ExecutionContext(
        session=Session(),
        paths=paths,
        memory=MemoryStore(paths),
        blackbox=bb,
        keychain=KeychainStore(backend=InMemorySecretBackend()),
        accounts=AccountRegistry(),
    )
    ctx.session.activate()
    executor = ActionExecutor(registry)

    try:
        obs_res = await executor.execute("browser_observe", {}, ctx, call_epoch=ctx.session.generation_epoch)
        assert obs_res.ok and obs_res.tainted is True
        assert '[21] button "To-do"' in obs_res.summary
        assert ctx.env_rev == 1

        # Simulate external page advance -> old expected_rev=1 must fail safely
        ctx.env_rev = 2
        stale = await executor.execute(
            "browser_click",
            {"element_id": 21, "expected_rev": 1},
            ctx,
            call_epoch=ctx.session.generation_epoch,
        )
        assert not stale.ok and "STALE_TARGET" in stale.warnings

        # Matching expected_rev=2 succeeds
        ok_click = await executor.execute(
            "browser_click",
            {"element_id": 21, "expected_rev": 2},
            ctx,
            call_epoch=ctx.session.generation_epoch,
        )
        assert ok_click.ok and ctx.env_rev == 2
    finally:
        bb.close()


@pytest.mark.asyncio
async def test_shoulder_and_mcp_browser_backends(tmp_path: Path) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "app": "Shoulder",
                "title": "Overleaf",
                "url": "https://www.overleaf.com",
                "tab_id": "t1",
                "state_rev": 7,
                "elements": [{"id": 1, "role": "button", "label": "New Project"}],
            },
        )

    shoulder = ShoulderBrowserBackend()
    shoulder._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler), base_url="http://127.0.0.1:9223")
    try:
        obs = await shoulder.observe()
        assert obs.app_name == "Shoulder"
        assert obs.state_rev == 7
        assert '[1] button "New Project"' in obs.to_compact_text()
    finally:
        await shoulder.close()

    class _FakeMcp:
        async def call_tool(self, _srv: str, tool: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": '{"app":"Chrome","title":"MCP Page","url":"https://example.com","elements":[{"id":3,"role":"link","label":"Docs"}]}',
                    }
                ]
            }

    mcp_backend = McpBrowserBackend(_FakeMcp())  # type: ignore[arg-type]
    obs2 = await mcp_backend.observe()
    assert obs2.title == "MCP Page"
    assert obs2.elements[0].ref_id == 3


def test_claude_and_codex_adapter_command_formatting() -> None:
    spec = TaskSpec(
        task_id="wm-001",
        agent="claude",
        instruction="Investigate auth bug",
        constraints=["Do not modify DB schema"],
    )
    claude = ClaudeCodeAdapter(binary_path="/usr/bin/claude")
    assert claude.build_submit_args("/usr/bin/claude", spec) == [
        "/usr/bin/claude",
        "-p",
        "Investigate auth bug\n\nConstraints:\n- Do not modify DB schema",
        "--output-format",
        "json",
    ]
    assert claude.build_steer_args("/usr/bin/claude", spec, "Keep tests green", "sess-9") == [
        "/usr/bin/claude",
        "-p",
        "Keep tests green",
        "--resume",
        "sess-9",
        "--output-format",
        "json",
    ]
    summary, sid, report = claude.parse_output(
        spec, '{"result":"Fixed refresh token bug.","session_id":"sess-9"}', "", 0
    )
    assert summary == "Fixed refresh token bug."
    assert sid == "sess-9"
    assert "Fixed refresh token bug" in report

    codex = CodexAdapter(binary_path="/usr/bin/codex")
    assert codex.build_steer_args("/usr/bin/codex", spec, "Add unit test", "cx-1") == [
        "/usr/bin/codex",
        "exec",
        "resume",
        "cx-1",
        "Add unit test",
    ]
