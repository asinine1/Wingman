"""Atomic persistent memory hierarchy with untrusted-data taint protection."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from wingman.config import WingmanPaths


class TaintedMemoryError(PermissionError):
    """Raised when untrusted or tainted context attempts to mutate durable memory."""


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file + os.replace in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return slug or "default"


class MemoryStore:
    """Manages $WINGMAN_HOME/memory/{memory.md, session.md, projects/} and tasks.json."""

    def __init__(self, paths: WingmanPaths) -> None:
        self.paths = paths
        self.paths.ensure_directories()
        self.memory_file = self.paths.memory_dir / "memory.md"
        self.session_file = self.paths.memory_dir / "session.md"
        self.projects_dir = self.paths.memory_dir / "projects"
        self.tasks_file = self.paths.tasks_dir / "tasks.json"

    def read_memory(self) -> str:
        if not self.memory_file.exists():
            return ""
        return self.memory_file.read_text(encoding="utf-8")

    def remember(
        self,
        fact: str,
        *,
        source: str,
        turn_tainted: bool,
        confirmed: bool = False,
    ) -> None:
        """Append a durable fact to memory.md if taint and provenance checks pass."""
        cleaned = fact.strip()
        if not cleaned:
            return
        if source != "user" and not confirmed:
            raise TaintedMemoryError(
                f"Blocked durable memory write from non-user source={source!r} without confirmation."
            )
        if turn_tainted and not confirmed:
            raise TaintedMemoryError(
                "Blocked automatic durable memory write during a tainted turn without confirmation."
            )

        existing = self.read_memory()
        lines = [ln for ln in existing.splitlines() if ln.strip()]
        bullet = f"- {cleaned}"
        if bullet not in lines:
            lines.append(bullet)
        atomic_write_text(self.memory_file, "\n".join(lines) + "\n")

    def forget(self, substring: str) -> int:
        """Remove durable memory lines matching `substring` (case-insensitive). Returns removed count."""
        needle = substring.strip().lower()
        if not needle or not self.memory_file.exists():
            return 0
        lines = self.memory_file.read_text(encoding="utf-8").splitlines()
        kept = [ln for ln in lines if needle not in ln.lower()]
        removed = len(lines) - len(kept)
        if removed > 0:
            body = ("\n".join(kept) + "\n") if kept else ""
            atomic_write_text(self.memory_file, body)
        return removed

    def recall(self, query: str = "", *, limit: int = 8) -> list[str]:
        """Search durable and project memory lines matching `query`."""
        terms = [t for t in query.lower().split() if t]
        candidates: list[str] = []
        if self.memory_file.exists():
            candidates.extend(
                ln.lstrip("- ").strip()
                for ln in self.memory_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            )
        for proj_file in sorted(self.projects_dir.glob("*.md")):
            tag = proj_file.stem
            for ln in proj_file.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    candidates.append(f"[{tag}] {ln.lstrip('- ').strip()}")

        if not terms:
            return candidates[-limit:]
        scored = []
        for item in candidates:
            low = item.lower()
            hits = sum(1 for t in terms if t in low)
            if hits > 0:
                scored.append((hits, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def write_session_summary(self, summary: str) -> None:
        atomic_write_text(self.session_file, summary.strip() + "\n")

    def read_session_summary(self) -> str:
        if not self.session_file.exists():
            return ""
        return self.session_file.read_text(encoding="utf-8")

    def save_project_note(
        self,
        project: str,
        note: str,
        *,
        source: str,
        turn_tainted: bool,
        confirmed: bool = False,
    ) -> Path:
        if (source != "user" or turn_tainted) and not confirmed:
            raise TaintedMemoryError("Blocked project memory write from tainted/non-user source.")
        target = self.projects_dir / f"{_slugify(project)}.md"
        existing = target.read_text(encoding="utf-8") if target.exists() else ""
        lines = [ln for ln in existing.splitlines() if ln.strip()]
        bullet = f"- {note.strip()}"
        if bullet not in lines:
            lines.append(bullet)
        atomic_write_text(target, "\n".join(lines) + "\n")
        return target

    def list_projects(self) -> list[str]:
        return sorted(p.stem for p in self.projects_dir.glob("*.md"))

    def load_tasks(self) -> dict[str, Any]:
        if not self.tasks_file.exists():
            return {"tasks": {}}
        return json.loads(self.tasks_file.read_text(encoding="utf-8"))

    def save_tasks(self, data: dict[str, Any]) -> None:
        atomic_write_text(self.tasks_file, json.dumps(data, indent=2, sort_keys=True) + "\n")
