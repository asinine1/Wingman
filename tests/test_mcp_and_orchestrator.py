from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from wingman.config import McpServerConfig, WingmanConfig
from wingman.inference.engine import InferenceEngine
from wingman.inference.router import ModeRouter
from wingman.memory.keychain import InMemorySecretBackend, KeychainStore
from wingman.runtime.orchestrator import TurnOrchestrator
from wingman.tools.mcp_client import McpClientManager


class _FakeKVCache:
    def __init__(self) -> None:
        self.offset = 0

    def trim(self, n: int) -> int:
        self.offset -= n
        return n


@dataclass
class _FakeArraysCache:
    state: list[list[int]]


class _FakeModelBackend:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self._resp_idx = 0
        self._vocab: dict[str, int] = {"<|eos|>": 0}
        self._rev: dict[int, str] = {0: "<|eos|>"}
        self._active_queue: list[int] = []
        self.prefilled_texts: list[str] = []

    @property
    def eos_token_id(self) -> int:
        return 0

    @property
    def active_memory_mb(self) -> float:
        return 128.0

    @property
    def peak_memory_mb(self) -> float:
        return 156.0

    def load(self) -> float:
        return 1.0

    def unload(self) -> None:
        return None

    def make_cache(self) -> list[Any]:
        return [_FakeArraysCache(state=[[0]]), _FakeKVCache()]

    def encode(self, text: str) -> list[int]:
        ids = []
        for ch in text:
            if ch not in self._vocab:
                tid = len(self._vocab)
                self._vocab[ch] = tid
                self._rev[tid] = ch
            ids.append(self._vocab[ch])
        return ids

    def decode_token(self, token_id: int) -> str:
        return self._rev[token_id]

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        return messages[0]["content"]

    def prefill(self, cache: list[Any], token_ids: list[int], chunk_size: int = 512) -> Any:
        text = "".join(self._rev.get(i, "") for i in token_ids)
        self.prefilled_texts.append(text)
        cache[0].state[0].append(len(token_ids))
        cache[1].offset += len(token_ids)
        if "<|im_start|>assistant" in text and self._resp_idx < len(self.responses):
            resp = self.responses[self._resp_idx]
            self._resp_idx += 1
            self._active_queue = self.encode(resp) + [0]
        return {"next": self._active_queue[0] if self._active_queue else 0}

    def step(self, cache: list[Any], token_id: int) -> Any:
        cache[1].offset += 1
        return {"next": self._active_queue[0] if self._active_queue else 0}

    def sample(self, logits: Any, temperature: float = 0.2) -> int:
        return self._active_queue.pop(0) if self._active_queue else 0

    def clear_metal_cache(self) -> None:
        return None


class _FakeMcpTransport:
    def __init__(self) -> None:
        self.connected = False
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def connect(self) -> None:
        self.connected = True

    async def close(self) -> None:
        self.connected = False

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": "list_issues",
                        "description": "List GitHub issues",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"repo": {"type": "string"}},
                            "required": ["repo"],
                        },
                    }
                ]
            }
        if method == "tools/call":
            self.calls.append((params["name"], params["arguments"]))
            return {"content": [{"type": "text", "text": "Issue #1: Fix session refresh"}], "isError": False}
        return {}


class _StubRouterBackend:
    def invoke(self, text: str) -> str:
        return "DIRECT"


@pytest.mark.asyncio
async def test_mcp_client_caches_schemas_and_taints_results(tmp_path: Path) -> None:
    cfg = WingmanConfig.load(home=tmp_path)
    cfg.paths.ensure_directories()
    transport = _FakeMcpTransport()
    mcp = McpClientManager(
        cfg.paths,
        servers={"github": McpServerConfig(name="github")},
        transports={"github": transport},
    )

    tools = await mcp.discover_tools("github")
    assert len(tools) == 1
    assert mcp.cache_file.exists()

    # Second call reads from local schema cache without hitting transport again
    transport2 = _FakeMcpTransport()
    mcp2 = McpClientManager(cfg.paths, transports={"github": transport2})
    cached = await mcp2.discover_tools("github")
    assert [t.name for t in cached] == ["list_issues"]
    assert transport2.connected is False

    built = mcp.build_tools("github", tools)
    assert built[0].name == "mcp_github__list_issues"


@pytest.mark.asyncio
async def test_turn_orchestrator_activates_skill_and_executes_tool(tmp_path: Path) -> None:
    cfg = WingmanConfig.load(home=tmp_path)
    cfg.inference.warmup_batch_sizes = [1]

    # Model Turn 1: calls activate_skill("system") -> Turn 2: calls get_current_time() -> Turn 3: speaks reply
    backend = _FakeModelBackend(
        [
            "<tool_call>\n<function=activate_skill>\n<parameter=skill_name>\nsystem\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_current_time>\n</function>\n</tool_call>",
            "It is currently local time.",
        ]
    )
    engine = InferenceEngine(cfg.inference, backend=backend)
    orch = TurnOrchestrator(
        cfg,
        engine=engine,
        router=ModeRouter(backend=_StubRouterBackend()),
        keychain=KeychainStore(backend=InMemorySecretBackend()),
    )

    try:
        await orch.startup()
        res = await orch.run_turn("What time is it?")
        assert res.outcome is not None
        assert res.outcome.spoken_text == "It is currently local time."
        assert [e["name"] for e in res.tool_events] == ["activate_skill", "get_current_time"]
        assert all(e["ok"] for e in res.tool_events)
        assert "<additional_tools>" in "".join(backend.prefilled_texts)
        assert len(orch.blackbox.recent_turns()) == 1
        assert len(orch.blackbox.recent_tool_calls()) == 2
    finally:
        await orch.shutdown()
