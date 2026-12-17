"""Black Box SQLite WAL telemetry, trace, and audit logger."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from wingman.config import WingmanPaths

_SENSITIVE_KEYS = frozenset({"token", "api_key", "apikey", "secret", "password", "authorization", "cookie"})


def redact_sensitive(obj: Any) -> Any:
    """Recursively redact credential-like fields before writing to Black Box logs."""
    if isinstance(obj, dict):
        return {
            k: ("[REDACTED]" if any(s in str(k).lower() for s in _SENSITIVE_KEYS) else redact_sensitive(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [redact_sensitive(v) for v in obj]
    return obj


class BlackBoxLogger:
    """Persists turns, router decisions, tool calls, confirmations, and audits in history.db."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @classmethod
    def from_paths(cls, paths: WingmanPaths) -> BlackBoxLogger:
        paths.ensure_directories()
        return cls(paths.blackbox_dir / "history.db")

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    epoch INTEGER NOT NULL,
                    user_text TEXT NOT NULL,
                    route TEXT NOT NULL,
                    route_ms REAL NOT NULL,
                    assistant_text TEXT NOT NULL,
                    prefill_ms REAL NOT NULL,
                    decode_tps REAL NOT NULL,
                    context_tokens INTEGER NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tool_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    epoch INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    ok INTEGER NOT NULL,
                    tainted INTEGER NOT NULL,
                    duration_ms REAL NOT NULL,
                    summary TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS confirmations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    confirmation_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    preview TEXT NOT NULL,
                    approved INTEGER NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    detail_json TEXT NOT NULL
                );
                """
            )

    def log_turn(
        self,
        *,
        session_id: str,
        epoch: int,
        user_text: str,
        route: str,
        route_ms: float,
        assistant_text: str,
        prefill_ms: float,
        decode_tps: float,
        context_tokens: int,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO turns
                (ts, session_id, epoch, user_text, route, route_ms, assistant_text, prefill_ms, decode_tps, context_tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    session_id,
                    epoch,
                    user_text,
                    route,
                    route_ms,
                    assistant_text,
                    prefill_ms,
                    decode_tps,
                    context_tokens,
                ),
            )

    def log_tool_call(
        self,
        *,
        session_id: str,
        epoch: int,
        tool_name: str,
        tier: str,
        arguments: dict[str, Any],
        ok: bool,
        tainted: bool,
        duration_ms: float,
        summary: str,
    ) -> None:
        safe_args = json.dumps(redact_sensitive(arguments), ensure_ascii=False)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO tool_calls
                (ts, session_id, epoch, tool_name, tier, arguments_json, ok, tainted, duration_ms, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    session_id,
                    epoch,
                    tool_name,
                    tier,
                    safe_args,
                    int(ok),
                    int(tainted),
                    duration_ms,
                    summary[:1000],
                ),
            )

    def log_confirmation(
        self,
        *,
        session_id: str,
        confirmation_id: str,
        tool_name: str,
        preview: str,
        approved: bool,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO confirmations (ts, session_id, confirmation_id, tool_name, preview, approved)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (time.time(), session_id, confirmation_id, tool_name, preview, int(approved)),
            )

    def log_audit(self, *, session_id: str, category: str, detail: dict[str, Any]) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO audit_events (ts, session_id, category, detail_json) VALUES (?, ?, ?, ?)",
                (time.time(), session_id, category, json.dumps(redact_sensitive(detail), ensure_ascii=False)),
            )

    def recent_tool_calls(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM tool_calls ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def recent_turns(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM turns ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def search_turns(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        like = f"%{query}%"
        rows = self._conn.execute(
            "SELECT * FROM turns WHERE user_text LIKE ? OR assistant_text LIKE ? ORDER BY id DESC LIMIT ?",
            (like, like, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
