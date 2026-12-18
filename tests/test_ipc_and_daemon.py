import asyncio
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from wingman.config import WingmanConfig
from wingman.inference.engine import InferenceEngine
from wingman.inference.router import ModeRouter
from wingman.memory.keychain import InMemorySecretBackend, KeychainStore
from wingman.runtime.daemon import WingmanDaemon
from wingman.runtime.orchestrator import TurnOrchestrator
from wingman.runtime.session import ResidencyState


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
        self._idx = 0
        self._vocab = {"<|eos|>": 0}
        self._rev = {0: "<|eos|>"}
        self._queue: list[int] = []
        self.loaded = False

    @property
    def eos_token_id(self) -> int:
        return 0

    @property
    def active_memory_mb(self) -> float:
        return 256.0 if self.loaded else 0.0

    @property
    def peak_memory_mb(self) -> float:
        return 256.0

    def load(self) -> float:
        self.loaded = True
        return 1.0

    def unload(self) -> None:
        self.loaded = False

    def make_cache(self) -> list[Any]:
        return [_FakeArraysCache(state=[[0]]), _FakeKVCache()]

    def encode(self, text: str) -> list[int]:
        out = []
        for ch in text:
            if ch not in self._vocab:
                tid = len(self._vocab)
                self._vocab[ch] = tid
                self._rev[tid] = ch
            out.append(self._vocab[ch])
        return out

    def decode_token(self, token_id: int) -> str:
        return self._rev[token_id]

    def format_chat(self, messages, *, tools=None, add_generation_prompt=True, enable_thinking=False) -> str:
        return messages[0]["content"]

    def prefill(self, cache, token_ids, chunk_size: int = 512):
        text = "".join(self._rev.get(i, "") for i in token_ids)
        cache[1].offset += len(token_ids)
        if "<|im_start|>assistant" in text and self._idx < len(self.responses):
            self._queue = self.encode(self.responses[self._idx]) + [0]
            self._idx += 1
        return 0

    def step(self, cache, token_id):
        cache[1].offset += 1
        return 0

    def sample(self, logits, temperature: float = 0.2) -> int:
        return self._queue.pop(0) if self._queue else 0

    def clear_metal_cache(self) -> None:
        return None


class _StubRouter:
    def invoke(self, text: str) -> str:
        return "DIRECT"


async def _rpc(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, req_id: str, method: str, params=None):
    payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
    writer.write((json.dumps(payload) + "\n").encode("utf-8"))
    await writer.drain()

    pushed: list[dict[str, Any]] = []
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=5.0)
        msg = json.loads(line.decode("utf-8"))
        if msg.get("id") == req_id:
            return msg.get("result"), msg.get("error"), pushed
        pushed.append(msg)


@pytest.mark.asyncio
async def test_daemon_uds_ipc_chat_stop_confirm_and_dormancy(tmp_path: Path) -> None:
    cfg = WingmanConfig.load(home=tmp_path)
    cfg.inference.warmup_batch_sizes = [1]
    cfg.session.idle_unload_seconds = 1

    # macOS AF_UNIX paths are capped at 104 bytes; pytest tmp_path exceeds that.
    with tempfile.TemporaryDirectory(prefix="wm_", dir="/tmp") as sock_dir:
        cfg.paths.socket_path = Path(sock_dir) / "w.sock"
        await _run_ipc_daemon_assertions(cfg)


async def _run_ipc_daemon_assertions(cfg: WingmanConfig) -> None:

    backend = _FakeModelBackend(
        [
            "Hello from Wingman IPC!",
            "<tool_call>\n<function=activate_skill>\n<parameter=skill_name>\nsystem\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=run_shell>\n<parameter=command>\necho hi\n</parameter>\n</function>\n</tool_call>",
            "Ran echo hi.",
        ]
    )
    orch = TurnOrchestrator(
        cfg,
        engine=InferenceEngine(cfg.inference, backend=backend),
        router=ModeRouter(backend=_StubRouter()),
        keychain=KeychainStore(backend=InMemorySecretBackend()),
    )
    daemon = WingmanDaemon(cfg, orchestrator=orch, idle_poll_seconds=0.1)

    await daemon.start(warmup=True)
    try:
        reader, writer = await asyncio.open_unix_connection(str(cfg.paths.socket_path))
        try:
            # 1. Verify status & hangar
            snap, err, _ = await _rpc(reader, writer, "1", "session.status")
            assert err is None and snap["residency"] == "ACTIVE"

            hangar, err, _ = await _rpc(reader, writer, "2", "hangar.list")
            assert err is None and any(s["name"] == "system" for s in hangar["skills"])
            assert hangar["user_skills_dir"]
            assert all("source_dir" in s for s in hangar["skills"])

            # 2b. Create a skill template in Hangar + connect Composio + add MCP + toggle voice dry-run
            created, err, _ = await _rpc(
                reader, writer, "2b", "hangar.install", {"name": "notes_helper", "description": "Read Apple Notes"}
            )
            assert err is None and created["name"] == "notes_helper"
            assert (cfg.paths.skills_dir / "notes_helper" / "manifest.json").exists()

            comp, err, _ = await _rpc(
                reader,
                writer,
                "2c",
                "fleet.connect_composio",
                {"api_key": "cmp_secret_123", "provider": "gmail", "account_label": "school"},
            )
            assert err is None and comp["composio_connected"] is True
            assert orch.keychain.get("composio.api_key") == "cmp_secret_123"
            # Verify secret never leaks into config.toml
            assert "cmp_secret_123" not in cfg.paths.config_file.read_text(encoding="utf-8")

            mcp_res, err, _ = await _rpc(
                reader,
                writer,
                "2d",
                "fleet.add_mcp",
                {"name": "github", "transport": "http", "url": "https://example.com/mcp", "connect_now": False},
            )
            assert err is None and mcp_res["name"] == "github"
            assert "[mcp.github]" in cfg.paths.config_file.read_text(encoding="utf-8")

            v_start, err, _ = await _rpc(reader, writer, "2e", "cabin.voice_start", {"dry_run": True})
            assert err is None
            v_stop, err, _ = await _rpc(reader, writer, "2f", "cabin.voice_stop")
            assert err is None and v_stop["voice_active"] is False

            # 2. Send text and receive streaming delta + turn_complete
            res, err, pushed = await _rpc(reader, writer, "3", "cabin.send_text", {"text": "Hi"})
            assert err is None and res["residency"] == "ACTIVE"
            assert any(p["method"] == "cabin.turn_complete" for p in pushed)

            # 3. Confirmation round-trip over IPC
            async def _approve_when_prompted() -> None:
                while not daemon._pending_confirmations:
                    await asyncio.sleep(0.01)
                cid = next(iter(daemon._pending_confirmations))
                r2, w2 = await asyncio.open_unix_connection(str(cfg.paths.socket_path))
                try:
                    c_res, c_err, _ = await _rpc(
                        r2, w2, "c1", "action.confirm", {"confirmation_id": cid, "approved": True}
                    )
                    assert c_err is None and c_res["resolved"] is True
                finally:
                    w2.close()
                    await w2.wait_closed()

            approver = asyncio.create_task(_approve_when_prompted())
            res2, err2, pushed2 = await _rpc(reader, writer, "4", "cabin.send_text", {"text": "Run echo hi"})
            await approver
            assert err2 is None
            assert any(p["method"] == "cabin.confirmation_required" for p in pushed2)

            # 4. P0 stop bumps epoch cleanly
            stop_res, stop_err, _ = await _rpc(reader, writer, "5", "cabin.stop")
            assert stop_err is None and stop_res["epoch"] > 0

            # 5. Inactivity watchdog automatically enters DORMANT & unloads model
            await asyncio.sleep(1.25)
            assert orch.session.state == ResidencyState.DORMANT
            assert orch.engine.is_loaded is False
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await daemon.stop()
