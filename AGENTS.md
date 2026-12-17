# AGENTS.md

Conventions for contributors and coding agents working in the Wingman repository.

## Project Architecture

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the complete system specification.

Key rules:
- **Runtime data stays out of Git:** Never write user memory, `history.db`, task artifacts, sockets, or keys inside the repo. Use `$WINGMAN_HOME` (defaults to `~/Library/Application Support/Wingman/`).
- **Single-owner MLX thread:** Only `InferenceEngine` may touch `LFM3` weights, `prompt_cache`, or Metal evaluations. All other subsystems communicate via `EventBus`.
- **Epoch fencing:** Every `P0` interrupt increments `Session.generation_epoch`. Check epoch before committing output or executing actions.
- **Executor-enforced safety:** Permissions, multi-account disambiguation, `state_rev` validation, confirmation gates, and `tainted` memory guards live in runtime code—never rely solely on prompt instructions.
- **Portability:** Keep core inference lean (`LFM3-1.7B` + `laya-mlx`), zero mandatory PyTorch or 30B+ core dependencies.

## Development Commands

```bash
uv sync
uv run pytest
uv run wingman chat
uv run wingman bench phase0
```
