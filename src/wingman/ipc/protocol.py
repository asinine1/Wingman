"""Typed NDJSON JSON-RPC 2.0 + event stream protocol for wingmand <-> Wingman.app."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class RpcRequest:
    id: str
    method: str
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json_line(cls, line: str) -> RpcRequest:
        raw = json.loads(line)
        return cls(
            id=str(raw.get("id", "")),
            method=str(raw["method"]),
            params=dict(raw.get("params") or {}),
        )


def format_rpc_response(req_id: str, result: Any = None, *, error: str | None = None) -> str:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id}
    if error is not None:
        payload["error"] = {"message": error}
    else:
        payload["result"] = result
    return json.dumps(payload, ensure_ascii=False) + "\n"


def format_stream_notification(event_name: str, data: dict[str, Any]) -> str:
    payload = {"jsonrpc": "2.0", "method": event_name, "params": data}
    return json.dumps(payload, ensure_ascii=False) + "\n"


@dataclass(slots=True)
class StateSnapshot:
    residency: str
    epoch: int
    context_tokens: int
    max_context_tokens: int
    active_memory_mb: float
    model_loaded: bool
    router_loaded: bool
    active_action: str = ""
    voice_active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
