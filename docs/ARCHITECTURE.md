# Wingman — Architecture & Design Specification

**Tagline:** *Always in your corner.*  
**Version:** 0.3 (Consolidated Design Spec)  
**Platform:** macOS 15+ / Apple Silicon  
**Distribution Model:** Source-available, non-commercial personal & friend-sharing (`PolyForm-Noncommercial-1.0.0` + Wingman brand/trademark notice)

---

## 1. Vision & Core Principles

Wingman is a **local-first, full-duplex, event-driven personal intelligence runtime and macOS interface**. Rather than behaving like a turn-based chat window or trying to replace frontier coding models, Wingman acts as a fast, persistent chief of staff beside you—operating apps, remembering preferences, executing safe actions in real time as you speak, and delegating heavy engineering/research asynchronously to stronger agents.

### Core Principles

- **Local intelligence & portability first:** Core stack (`LFM3-1.7B` + `laya-mlx`) fits comfortably on mainstream Apple Silicon Macs (~3.2 GB active MLX memory for inference + routing), with no mandatory 35B+ model dependency.
- **Continuous, interruptible inference:** Persistent state across turns with token-boundary interruption and ~13 ms event injection rather than full-context re-prefill.
- **Actionable-chunk full-duplex interaction:** Safe, reversible commands execute mid-utterance as actionable speech chunks stabilize, while consequential actions wait for completion and explicit confirmation.
- **Semantic-first, API-first hierarchy:** Deterministic commands → Direct APIs → Composio / MCP → Semantic browser → macOS Accessibility → Apple Vision OCR → On-demand cropped VLM.
- **Dynamic skill loading:** Keep the active context lean (`base_system` checkpoint + compact skill index); load `SKILL.md` and tool schemas on demand via `<additional_tools>`.
- **Executor-enforced safety:** Permissions, multi-account disambiguation, confirmation gates, stale-target checks, and untrusted-data memory tainting are enforced in runtime code, never left solely to prompts.
- **Ephemeral conversational residency, always-on background supervision:** Models unload after 10 minutes of idle or explicit goodbye (`DORMANT` <200 MB), while `Autopilot` continues tracking delegated tasks and triggers.

### Non-Goals

- Training a new foundation model.
- Replacing frontier coding/reasoning agents (`Codex`, `Claude Code`, `Antigravity`).
- Bundling heavy 30B+ models in the core portable runtime.
- Dumping raw DOM trees or hundreds of unused MCP schemas into active context.
- Generating tokens while idle or requiring a heavy permanent chat window.

---

## 2. Product Surfaces (Branding & UX)

Wingman uses a two-tier desktop experience paired with six cohesive product surfaces:

- **Always-On Floating `Cabin` Pill (Skydive-inspired):** Minimal `.nonactivatingPanel` overlay floating above active apps for voice waveform, live partial transcript, quick typed input (`⌘⇧Space`), active action status, inline confirmations, and 1-click `P0` Stop—without stealing focus.
- **Full `Wingman.app` Control Center:**
  - **Cabin:** Full conversational timeline, collapsible `<think>` blocks, inline tool cards, and expandable agent technical reports.
  - **Hangar:** Modular skill registry—enable/disable skills, inspect `SKILL.md` and requested permissions, install local packages.
  - **Fleet:** Connected external agents (`Codex`, `Claude Code`, `Antigravity`, optional custom endpoints), MCP servers, and multi-account service integrations (`personal` vs `school` vs `work`).
  - **Flight Deck:** Model selection, residency/thermal timers, Quiet Hours, live 32K context gauge + manual compaction, and per-skill permission policy (`Allow` / `Ask` / `Deny`).
  - **Autopilot:** Active delegated tasks, steering/cancellation controls, cron schedules, and event triggers.
  - **Black Box:** Live `EventBus` & `ActionExecutor` traces, `history.db` search, latency/RAM telemetry, and confirmation/taint audit logs.

---

## 3. System Topology, IPC & Repo Separation

### 3.1 Process Split

1. **`wingmand` (Python 3.11+ daemon, managed with `uv`):**
   - Owns the priority `EventBus`, `Session` lifecycle, MLX `InferenceEngine` (`LFM3-1.7B`, `laya-mlx`), audio inference (`Silero VAD`, `Parakeet TDT`, `Kokoro 82M`), `MemoryStore` / `Black Box`, `Hangar` skill registry, `ToolRouter`, `ActionExecutor`, MCP/Composio, and `Autopilot` supervisor.
   - Keeping audio models and MLX LLMs in one Python daemon eliminates cross-process audio buffer copies and unifies Apple Silicon memory residency.
2. **`Wingman.app` (SwiftUI, macOS 15+):**
   - Owns the floating `Cabin` pill, 6-surface desktop UI, menu bar extra, global hotkey, and TCC-scoped native macOS bridges (`VoiceProcessingIO` mic capture with hardware AEC, `ScreenCaptureKit`, `NSWorkspace`/`AXObserver` push events, Keychain, `UNUserNotificationCenter`).
3. **Hybrid `MacOSPlatformProvider`:**
   - Python provides a `PyObjC` backend so `wingmand` runs completely headless from CLI (`wingman chat` / `wingman daemon`) for Phase 0–4 development and pytest without Xcode.
   - When `Wingman.app` is connected, privileged/TCC-sensitive operations (`VoiceProcessingIO`, `ScreenCaptureKit`) route cleanly through the signed `.app` Native Bridge.

### 3.2 Local IPC (`wingmand` ↔ `Wingman.app`)

- **Transport:** Unix domain socket at `$WINGMAN_HOME/run/wingman.sock` (`0600` permissions, zero network ports exposed).
- **Wire Protocol:** **NDJSON** (newline-delimited JSON-RPC 2.0 requests + server-pushed event stream) for sub-millisecond `P0` stops, live transcript partials, action chips, `Autopilot` updates, and `Black Box` traces.

### 3.3 Runtime Data Separation (`$WINGMAN_HOME`)

All user state lives outside the Git checkout in `~/Library/Application Support/Wingman/` (overrideable via `WINGMAN_HOME` for tests and benchmarks):

```text
$WINGMAN_HOME/
├── config.toml              # Flight Deck configuration
├── run/wingman.sock         # Local IPC socket
├── cache/mcp_schemas.json   # Cached MCP tool metadata
├── memory/
│   ├── memory.md            # Durable user facts & preferences
│   ├── session.md           # Rolling session summary & active constraints
│   └── projects/<slug>.md   # On-demand project memory
├── tasks/
│   ├── tasks.json           # Active & recent task index
│   └── <task_id>/           # metadata.json, instructions.md, events.jsonl, report.md, artifacts/
├── autopilot/jobs.json      # Scheduled tasks & trigger definitions
├── blackbox/history.db      # SQLite WAL: turns, tool calls, decisions, telemetry, audit log
└── skills/                  # User-installed third-party Hangar skills
```

### 3.4 Repository Layout

```text
Wingman/
├── pyproject.toml
├── config.example.toml
├── LICENSE
├── NOTICE
├── README.md
├── AGENTS.md
├── docs/
│   └── ARCHITECTURE.md
├── src/wingman/
│   ├── cli.py               # `wingman` CLI (daemon, text Cabin REPL, bench, doctor)
│   ├── config.py            # Typed config + $WINGMAN_HOME resolution
│   ├── ipc/                 # UDS NDJSON server & typed protocol messages
│   ├── runtime/             # EventBus, Event types, Session state machine, Autopilot supervisor
│   ├── inference/           # MLX engine, interruptible decoder, hybrid cache checkpoints, laya-mlx router, compaction
│   ├── audio/               # Capture, EchoGuard, Silero VAD, Parakeet STT, ActionableChunker, Kokoro TTS, barge-in
│   ├── perception/          # EnvState + semantic diffs, MacOSPlatformProvider, AX, ScreenCaptureKit, OCR, VLM
│   ├── tools/               # Tool protocol, Hangar registry, ToolRouter, ActionExecutor, permissions, MCP client
│   ├── skills/              # Built-in skills (interface, browser, computer, composio, system)
│   ├── agents/              # Fleet AgentAdapters (codex, claude, antigravity, optional custom)
│   └── memory/              # Atomic memory store, taint guard, Black Box SQLite, Keychain
├── app/WingmanApp/          # SwiftUI macOS 15+ app + floating Cabin pill
├── benchmarks/              # Phase 0..6 benchmark suites
└── tests/
```

---

## 4. Event Bus & Priority Scheduling

All subsystems communicate strictly through an `asyncio.PriorityQueue` keyed by `(priority, monotonic_seq)`:

| Priority | Events | Behavior |
|---|---|---|
| **P0** | `USER_INTERRUPT`, `USER_CANCEL`, emergency stop, continuous-action halt | Immediate preemption; bumps `generation_epoch`; halts TTS/scroll directly |
| **P1** | `TRANSCRIPT_CHUNK`, `TRANSCRIPT_STABLE`, `TEXT_INPUT`, `CONFIRMATION_RESPONSE`, task steering | Preempts active generation at next token boundary (~7–10 ms) |
| **P2** | `TOOL_COMPLETED`, `TOOL_FAILED`, `CONFIRMATION_REQUIRED` | Feeds awaited results back into active turn |
| **P3** | `APP_CHANGED`, `WINDOW_CHANGED`, `TAB_CHANGED`, `UI_UPDATE`, `PAGE_NAVIGATED` | Coalesced by `(type, scope)` to prevent UI bursts from flooding inference |
| **P4** | `AGENT_TASK_STARTED`, `AGENT_TASK_PROGRESS`, `AGENT_TASK_COMPLETED`, `AGENT_TASK_FAILED`, `TRIGGER_FIRED` | `Autopilot` notifications; never starve `P0`–`P2` |
| **P5** | `SESSION_IDLE`, `COMPACTION_REQUESTED`, `MODEL_UNLOADED` | Maintenance & residency housekeeping |

### Epoch Fencing

`Session` maintains a monotonically increasing `generation_epoch: int`. Any `P0` interrupt or superseding instruction increments `generation_epoch` immediately; buffered tokens or late tool calls carrying an older epoch are rejected by `ActionExecutor` before execution.

---

## 5. Inference & Routing Engine

### 5.1 Core Model Stack

| Role | Implementation | Notes |
|---|---|---|
| **Primary Intelligence** | `LFM3-1.7B` (`MLX` / `mlx_vlm.models.lfm3`) | 24-layer hybrid: `12 × ArraysCache` (conv, `L=7`), `6 × RotatingKVCache` (window `256`), `6 × KVCache` (full attention) |
| **Intent / Mode Router** | `laya-mlx` (`ModeRouter`) + Deterministic Fast-Path | Classifies `DIRECT` vs `THINK`; safe immediate halts (`stop`, `cancel`, `pause`) bypass LLM in <1 ms |
| **External / Heavy Intelligence** | `Fleet` tools (`Codex`, `Claude Code`, `Antigravity`, etc.) | No `DELEGATE` router mode and no 35B core requirement; `LFM3` invokes `Fleet` tools directly when needed |

### 5.2 Single-Owner MLX Actor & Hybrid Checkpointing

- **Single-owner GPU thread:** One dedicated async worker owns `LFM3` weights, `prompt_cache`, logits, and Metal evaluation.
- **Startup shape warmup:** Model warmup executes short dummy prefills (e.g., 1, 16, 64 tokens) to pre-compile Metal kernels and avoid cold-compile latency spikes on the first interruption.
- **Lightweight hybrid `CacheCheckpoint` (~8 MB):**
  - `KVCache` layers trim in place via `.trim(n)` (`O(1)` metadata).
  - `ArraysCache` + `RotatingKVCache` layers cannot be truncated backward, so checkpoints snapshot only those 18 small tensors (~7.98 MB total; ~0.22 ms copy, ~0.03 ms restore).
  - Checkpoints anchor:
    1. `base_system` (prefilled system prompt + compact Hangar index — reused across compactions).
    2. `turn_start` / `speculative_prefix` boundaries (rollback safety for STT revisions or aborted speculative branches).

### 5.3 Interruptible Decoding & Strategy A Injection

- The decoder steps **one token at a time** (bounded Metal async eval depth = 1) and checks a `threading.Event` interrupt flag at every token boundary.
- **Primary interruption path — Turn-delimited Strategy A:**
  - Close any interrupted assistant output with `<|im_end|>\n` and append `<|im_start|>user\n[EVENT: USER_INTERRUPT] ...<|im_end|>\n<|im_start|>assistant\n<think></think>` (or `<think>` in `THINK` mode) directly into the live cache.
  - Preserves the full KV + recurrent cache and switches tools/constraints mid-`<tool_call>` cleanly in ~13 ms.
- **Fallback path — Strategy B (Checkpoint rollback):**
  - Restore the `turn_start` / `spoken_prefix` `CacheCheckpoint`, commit only what was spoken to the user, and append the new user turn cleanly.

### 5.4 Phase 0 Verified Baseline (Measured on Local Hardware)

Measured prior to runtime scaffolding on `UraionLabs/LFM3-1.7B-MLX-oQ8e` and `laya-mlx`:

- **`LFM3-1.7B-MLX-oQ8e`:**
  - Load time: `533.5 ms` (`1,837.3 MB` model weights)
  - 4K context: `4,099 tok/s` prefill, `82.3 tok/s` decode, `2,037.7 MB` active / `2,487.1 MB` peak, `11.62 ms` median 15-tok inject (cold first small-batch compile was `347.33 ms`, establishing the warmup requirement)
  - 16K context: `6,377 tok/s` prefill, `107.8 tok/s` decode, `2,188.7 MB` active / `2,880.4 MB` peak, `17.78 ms` median 15-tok inject
  - 32K context: `5,113 tok/s` prefill, `97.1 tok/s` decode, `2,390.0 MB` active / `3,057.6 MB` peak, `25.44 ms` median 15-tok inject
  - Hybrid checkpoint: `7,982 KB` (~8 MB), `0.21–0.23 ms` snapshot, `0.02–0.04 ms` restore
  - Strategy A mid-`<tool_call>` pivot & constraint injection: `12.88–13.27 ms`, clean XML recovery; `DIRECT` → `THINK` transition succeeded on persistent cache
- **`laya-mlx`:**
  - Load time: `540.1 ms`
  - Footprint: `842.6 MB` MLX active (`934.7 MB` peak / `937.2 MB` process RSS)
  - Steady-state routing latency: `7.9–8.2 ms` (`17.5 ms` first call)
- **Combined active core (`LFM3` at 32K + `laya-mlx`):** `~3.23 GB` active memory, pure MLX, zero PyTorch dependency.

### 5.5 32K Context Budget & Compaction

| Utilization | Action |
|---|---|
| `< 16K` | Normal incremental prefill |
| `16K – 24K` | Aggressive coalescing/filtering of verbose env diffs |
| `24K – 28K` | Pre-stage session summary asynchronously during `IDLE` |
| `28K – 32K` or `DORMANT` | Summarize history preserving active objectives & task constraints → update `session.md` / `memory.md` atomically → restore `base_system` checkpoint → prefill summary + recent verbatim turns (`4–6K` target) |

---

## 6. Hangar, Tool Router, Action Executor & Memory

### 6.1 Hangar (Dynamic Skills)

Each skill contains `manifest.json`, `SKILL.md`, and `skill.py`:

- Base context carries only a compact Hangar index (`skill: 1-line summary` + hints) and core meta-tools (`activate_skill`, `speak`, `confirm`, `cancel`, `memory_query`).
- Leveraging `LFM3`'s native `defer_loading` and `<additional_tools>` chat-template support, `activate_skill` injects `SKILL.md` and tool schemas dynamically inside `<tool_response>` and sheds them on compaction.
- Third-party untrusted skills declare required permissions in `manifest.json` and run inside an isolated subprocess boundary without direct access to `$WINGMAN_HOME/memory/` or Keychain.

### 6.2 `ToolRouter` & `ActionExecutor`

- **Routing order:** `Deterministic` → `Direct API` → `Composio` → `MCP` → `Semantic Browser` → `macOS AX` → `Vision OCR` → `On-Demand VLM` (overridden when user intent explicitly targets UI/browser).
- **Executor-enforced pre-flight checks (every tool call):**
  1. `epoch == session.generation_epoch`
  2. Strict JSON schema validation
  3. Capability permission check (`Flight Deck` per-skill `Allow`/`Ask`/`Deny`)
  4. Multi-account disambiguation (never silently substitute `personal` vs `school` vs `work`)
  5. `state_rev` validation for UI/browser element IDs (`STALE_TARGET` recovery)
  6. `CONFIRMATION_REQUIRED` gate for consequential actions (send message/email, delete, purchase, submit, destructive shell)
- **Continuous Actions:** `ContinuousActionController` owns `start_scroll` / `stop_scroll`; `P0` cancels the ticker in <1 ms without LLM round-trip.
- **Resource Locks:** Async locks (`ui:pointer_keyboard`, `browser:active_tab`, `app:<id>`) prevent UI races while allowing parallel API/MCP/Fleet execution.

### 6.3 Memory Security & Black Box

- **Atomic writes** for `memory.md`, `session.md`, `projects/*.md`, `tasks.json`.
- **Taint guard:** Tool outputs from emails, webpages, documents, and external agents carry `tainted=True`. `MemoryStore` blocks automatic writes to durable memory during tainted turns unless explicitly confirmed by the user.
- **Keychain-only secrets:** Tokens, API keys, and MCP credentials live exclusively in macOS Keychain.
- **Black Box (`history.db`):** SQLite WAL logs every turn, `ModeRouter` decision, redacted tool call/result, permission decision, confirmation, compaction, and memory diff.

---

## 7. Fleet & Autopilot

### 7.1 Native MCP Client & Optional Multi-Account Composio

- **MCP Client:** Supports `stdio` and Streamable HTTP / SSE; caches compact schema summaries locally (`mcp_schemas.json`); lazy-loads schemas on skill activation; enforces `ActionExecutor` permissions and `P0` cancellation independently of the server.
- **Composio (Optional):** Completely optional in `Fleet`. Uses explicit `AccountRegistry` labels (`gmail:personal`, `gmail:school`, `github:xtrabase`) and audits cloud-routed data flows in `Black Box`.

### 7.2 Browser Skill

- Unified `BrowserBackend` protocol implemented across `Browser MCP`, `Shoulder`, and `Playwright/CDP` (benchmarked identically in Phase 2).
- Compact element-ref representation (`[21] button "To-do"`) bound to `(tab_id, state_rev)`; event-driven `PAGE_NAVIGATED`/`UI_UPDATE` diffs where supported, bounded post-action re-observe otherwise.

### 7.3 Interface Skill (`AgentAdapter`) & Task Steering

- Adapters for `codex`, `claude`, `antigravity`, and optional custom endpoints expose capability flags `{supports_steer, supports_cancel, supports_stream, supports_resume}`.
- Follow-up constraints (*"Also tell Codex not to change the database schema"*) resolve the active `task_id` in `tasks.json` and call `steer()` (or clean interrupt+resume on the same session ID if live steer isn't supported) instead of spawning duplicate tasks.
- Full technical logs/reports persist to `$WINGMAN_HOME/tasks/<id>/`; `LFM3` sees only a compact `NormalizedAgentResult`.

### 7.4 Autopilot (Background Supervisor)

- Runs inside the <200 MB dormant supervisor independently of `LFM3` residency.
- Manages delegated `AgentAdapter` jobs, cron schedules (`jobs.json`), and triggers; reconciles active tasks across daemon restarts.
- Background work **never** resets the 10-minute `IDLE → DORMANT` timer.
- During `DORMANT`, completions persist results and fire native macOS notifications while queuing spoken briefings for next activation (respecting Quiet Hours).

---

## 8. Full-Duplex Audio & Native macOS Control

### 8.1 Full-Duplex Audio & Actionable-Chunk Streaming

- **Hardware AEC + EchoGuard:** `VoiceProcessingIO` (`AVAudioEngine`) in `Wingman.app` cancels TTS playback from the mic input without extra ML RAM, backed by `EchoGuard` playback-window gating.
- **Input:** `1.0 s` rolling pre-buffer → `Silero VAD` (CPU ONNX, ~10–30 MB) → streaming `Parakeet TDT` (`parakeet-mlx`).
- **`ActionableChunker` (live mid-utterance execution):**
  - `TRANSCRIPT_PARTIAL` displays live in `Cabin` only (never enters model state).
  - As complete, low-risk clauses stabilize (`TRANSCRIPT_CHUNK`, e.g., `"open Google Classroom"` before `"and scroll to the math section"`), they inject immediately into `LFM3` via Strategy A (~13 ms) and execute **safe, reversible** actions silently while the user keeps talking.
  - While `VAD` indicates active user speech, `Kokoro` TTS stays silent (visual action chip updates in the `Cabin` pill) and only speaks after `SPEECH_END`. Consequential actions never run before `SPEECH_END` + confirmation.
  - An 8 MB `CacheCheckpoint` guards speculative prefixes against trailing STT revisions.
- **Streaming TTS & Barge-In:** `SpokenStreamSplitter` strips `<think>` and `<tool_call>` spans and streams natural-language phrases to `Kokoro 82M` (`MLX-Audio`). Sustained post-AEC speech during playback emits `P0 USER_INTERRUPT`, flushes TTS in <20 ms, records the exact `spoken_prefix` heard by the user, and updates `LFM3`.

### 8.2 Native macOS Control (`perception/` + `skills/computer/`)

- **External `EnvState`:** `NSWorkspace` + `AXObserver` track active app, window, focus, and semantic diffs outside `LFM3`.
- **Three-tier hierarchy:**
  1. **Accessibility (`AXUIElement`):** Filtered semantic tree + `AXPress` / `AXSetValue` (cursor-free when possible).
  2. **Apple Vision OCR (`VNRecognizeTextRequest`):** Text + bounding boxes for unlabelled/custom UIs.
  3. **On-Demand VLM (`mlx-vlm` + `ScreenCaptureKit`):** Unloaded (`0 GB`) by default; loads on demand using cropped window/region frames and evicts afterward.
- **Physical Input:** `CoreGraphics` (`CGEvent`) pointer/keyboard/continuous scroll guarded by `ui:pointer_keyboard` lock and `state_rev`.

---

## 9. Session Lifecycle & Resource Targets

- **`ACTIVE`:** `LFM3` + `laya-mlx` + audio stack loaded; mic + listeners live.
- **`IDLE`:** Models and persistent cache stay warm; zero idle GPU generation; inactivity timer running.
- **`DORMANT` (10 min idle or explicit goodbye):** Compact session → update `memory.md` / `session.md` / `tasks.json` atomically → release model & cache RAM → stop mic/screen capture → `Autopilot` supervisor stays alive (<200 MB).
- **Reactivation:** Dock icon, menu bar control, or global hotkey (`< 1 s` target).

### Target Budgets (Portable Core)

- **Core active RAM (text/voice without VLM):** ~4.5–6.5 GB (`LFM3` 2.4 GB + `laya-mlx` 0.84 GB + `Parakeet` 1–1.5 GB + `Kokoro` 0.3 GB + `VAD`/runtime 0.3 GB).
- **Dormant RAM:** < 200 MB.
- **Key latency targets:** Short-event injection `< 30 ms` (verified `11.6–25.4 ms` across 4K–32K), interruption handling `< 150 ms`, end-of-speech/chunk to action initiation `< 500 ms`, end-of-speech to first spoken audio `< 1 s`.

---

## 10. Phased Implementation Roadmap

- **Phase 0 — Inference & Routing Core (`wingman chat`):** `pyproject.toml` (`uv`), `$WINGMAN_HOME` config, `EventBus`, `LFM3` single-owner MLX actor, Strategy A + `CacheCheckpoint`, `laya-mlx` `ModeRouter`, 32K compaction, Phase 0 benchmark suite, interactive text harness.
- **Phase 1 — Hangar, Executor & Memory:** Skill manifest/dynamic `<additional_tools>` loader, `ToolRouter`, `ActionExecutor` safety gates + `ContinuousActionController`, `memory.md`/`history.db`/Keychain, generic MCP client, optional Composio.
- **Phase 2 — Browser & Interface:** `BrowserBackend` (`Browser MCP`, `Shoulder`, `Playwright`) benchmarks, `AgentAdapter` (`Codex`, `Claude`, `Antigravity`), task steering, `Autopilot` background persistence.
- **Phase 3 — Full-Duplex Voice:** `Silero VAD`, `Parakeet-MLX`, `ActionableChunker`, `Kokoro` phrase streaming, AEC + `EchoGuard`, barge-in spoken-prefix sync.
- **Phase 4 — Native macOS Control:** `AXUIElement`/`AXObserver`, `ScreenCaptureKit`, Apple Vision OCR, on-demand cropped VLM, `CoreGraphics` input.
- **Phase 5 — `Wingman.app` (SwiftUI):** Floating Skydive-style `Cabin` pill, 6-surface desktop app, menu bar extra, global hotkey, TCC Native Bridge, dormancy & notifications.
- **Phase 6 — Optimization:** Thermal profiling, concurrent MLX contention tuning, proactive `Autopilot` triggers, and evaluation suite (`p50`/`p95`/`p99` at 4K/16K/32K).
