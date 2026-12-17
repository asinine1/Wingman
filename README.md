# Wingman

**Always in your corner.**

Wingman is a local-first, full-duplex, event-driven personal intelligence runtime and macOS interface built for Apple Silicon (`MLX`).

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the complete architecture, surface design, and phased roadmap.

## Surfaces

- **Cabin** — Main conversational interface (always-on Skydive-style floating voice/text pill + full timeline view)
- **Hangar** — Install, build, and manage modular skills
- **Fleet** — Connected agents (`Codex`, `Claude Code`, `Antigravity`), MCP servers, and external services
- **Flight Deck** — Model selection, routing (`laya-mlx`), permissions, and thermal/residency config
- **Autopilot** — Scheduled tasks, background agents, and event triggers
- **Black Box** — Execution traces, logs, diagnostics, and tool calls

## Quick Start (Phase 0)

```bash
uv sync
uv run pytest
uv run wingman chat
uv run wingman bench phase0
```

Configuration and runtime data live outside the repository in `~/Library/Application Support/Wingman/` (overrideable via `WINGMAN_HOME`).
