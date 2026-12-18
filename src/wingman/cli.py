"""Wingman CLI: interactive text-mode Cabin (`wingman chat`), benchmarks, and diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import queue
import sys
import threading
from pathlib import Path

from wingman.config import WingmanConfig
from wingman.inference.compaction import evaluate_context_pressure
from wingman.inference.engine import StreamDelta, resolve_lfm3_model_path
from wingman.inference.router import DeterministicAction, RouteOutcome
from wingman.runtime.events import Event, EventType, Priority
from wingman.runtime.orchestrator import TurnOrchestrator
from wingman.runtime.session import is_goodbye_utterance


def _start_stdin_reader(line_queue: queue.Queue[str | None]) -> threading.Thread:
    def _reader() -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:
                line_queue.put(None)
                return
            if line == "":
                line_queue.put(None)
                return
            line_queue.put(line.rstrip("\r\n"))

    t = threading.Thread(target=_reader, daemon=True, name="wingman-stdin")
    t.start()
    return t


async def _run_chat(args: argparse.Namespace) -> int:
    cfg = WingmanConfig.load()
    if args.model:
        cfg.inference.model_path = args.model
    if args.strategy:
        cfg.inference.injection_strategy = args.strategy
    if args.no_router:
        cfg.router.enabled = False

    line_queue: queue.Queue[str | None] = queue.Queue()
    _start_stdin_reader(line_queue)
    loop = asyncio.get_running_loop()

    async def read_next_line() -> str | None:
        return await loop.run_in_executor(None, line_queue.get)

    waiting_for_confirmation = False

    async def confirm_in_cli(confirmation_id: str, tool_name: str, preview: str) -> bool:
        nonlocal waiting_for_confirmation
        waiting_for_confirmation = True
        try:
            sys.stdout.write(f"\n[Confirm:{confirmation_id}] Allow {preview}? [y/N]: ")
            sys.stdout.flush()
            ans = await read_next_line()
            return ans is not None and ans.strip().lower() in ("y", "yes")
        finally:
            waiting_for_confirmation = False

    orch = TurnOrchestrator(cfg, confirm_callback=confirm_in_cli)

    print("Wingman Cabin (Phase 1 text harness) — warming up MLX & Hangar...")
    warm = await orch.startup()
    if cfg.router.enabled:
        print(f"  laya-mlx router ready in {warm['router_ms']:.1f} ms")
    else:
        print("  ModeRouter disabled (defaulting to DIRECT)")
    print(
        f"  LFM3 ready in {warm['load_ms']:.1f} ms "
        f"(shape warmup {warm['shape_warmup_ms']:.1f} ms, "
        f"base={int(warm['base_tokens'])} tok, mem={warm['active_memory_mb']:.1f} MB)"
    )
    print(
        "Commands: /think <msg>, /direct <msg>, /hangar, /fleet, /tasks, /memory, /blackbox, "
        "/compact, /stats, /bye.\nType while streaming to interrupt.\n"
    )

    try:
        while True:
            for b in orch.autopilot.drain_briefings():
                print(f"[Autopilot:{b.task_id} {b.agent} {b.status}] {b.summary}")
            sys.stdout.write("you> ")
            sys.stdout.flush()
            user_line = await read_next_line()
            if user_line is None:
                break
            text = user_line.strip()
            if not text:
                continue

            if text in ("/bye", "/quit", "/exit") or is_goodbye_utterance(text):
                print("wingman> Going dormant. Models unloaded.")
                break

            if text == "/hangar":
                for sk in orch.registry.list_skills():
                    status = "active" if sk.activated else ("enabled" if sk.manifest.enabled else "disabled")
                    print(f"  [{status}] {sk.manifest.name}: {sk.manifest.description} (tools={sk.tool_names})")
                continue

            if text == "/fleet":
                for ad in orch.autopilot.list_adapters():
                    print(
                        f"  agent={ad['id']:12s} available={ad['available']} "
                        f"steer={ad['supports_steer']} cancel={ad['supports_cancel']}"
                    )
                continue

            if text == "/tasks":
                tasks = orch.autopilot.list_tasks()
                if not tasks:
                    print("  [Autopilot] No delegated tasks.")
                for tid, info in sorted(tasks.items()):
                    print(f"  [{tid}] {info.get('agent')} status={info.get('status')}: {info.get('summary')}")
                continue

            if text == "/memory":
                items = orch.memory.recall(limit=15)
                print("  [memory.md]" if items else "  [memory.md] (empty)")
                for item in items:
                    print(f"  - {item}")
                continue

            if text == "/blackbox":
                calls = orch.blackbox.recent_tool_calls(limit=8)
                turns = orch.blackbox.recent_turns(limit=5)
                print(f"  [Black Box] recent turns={len(turns)}, tool_calls={len(calls)}")
                for c in calls:
                    print(f"    {c['tool_name']} [{c['tier']}] ok={bool(c['ok'])} ({c['duration_ms']:.1f} ms): {c['summary'][:80]}")
                continue

            if text == "/stats":
                pressure = evaluate_context_pressure(
                    orch.engine.state.context_tokens,
                    max_tokens=cfg.inference.max_context_tokens,
                    trigger_tokens=cfg.inference.compaction_trigger_tokens,
                )
                print(
                    f"[stats] epoch={orch.session.generation_epoch} "
                    f"ctx={orch.engine.state.context_tokens}/{cfg.inference.max_context_tokens} "
                    f"({pressure.pressure.value}) compactions={orch.engine.state.compaction_count} "
                    f"mem={orch.engine.backend.active_memory_mb:.1f} MB"
                )
                continue

            if text == "/compact":
                res = await orch.engine.compact_context()
                print(f"[compact] {res['before_tokens']} -> {res['after_tokens']} tok")
                continue

            forced_mode: str | None = None
            if text.startswith("/think "):
                forced_mode = "THINK"
                text = text[len("/think ") :].strip()
            elif text.startswith("/direct "):
                forced_mode = "DIRECT"
                text = text[len("/direct ") :].strip()

            def on_delta(delta: StreamDelta) -> None:
                if delta.thinking_delta:
                    sys.stdout.write(f"\033[2m{delta.thinking_delta}\033[0m")
                    sys.stdout.flush()
                if delta.spoken_delta:
                    sys.stdout.write(delta.spoken_delta)
                    sys.stdout.flush()

            def on_tool_result(name: str, args_dict: dict, res) -> None:
                status = "ok" if res.ok else "err"
                sys.stdout.write(f"\n  [tool:{name} {status} {res.duration_ms:.1f}ms] {res.summary.splitlines()[0][:100]}\n")
                sys.stdout.flush()

            sys.stdout.write("wingman> ")
            sys.stdout.flush()

            turn_task = asyncio.create_task(
                orch.run_turn(text, forced_mode=forced_mode, on_delta=on_delta, on_tool_result=on_tool_result)
            )

            pending_interrupt: str | None = None
            while not turn_task.done():
                if waiting_for_confirmation:
                    await asyncio.sleep(0.02)
                    continue
                try:
                    maybe_line = line_queue.get_nowait()
                    if maybe_line is None:
                        orch.engine.request_interrupt()
                        break
                    stripped = maybe_line.strip()
                    if stripped:
                        pending_interrupt = stripped
                        orch.session.bump_epoch()
                        orch.engine.request_interrupt()
                        await orch.bus.publish(
                            Event(
                                type=EventType.USER_INTERRUPT,
                                source="cabin.cli",
                                session_id=orch.session.session_id,
                                priority=Priority.P0_CRITICAL,
                                epoch=orch.session.generation_epoch,
                                payload={"text": stripped},
                            )
                        )
                        break
                except queue.Empty:
                    await asyncio.sleep(0.015)

            turn_res = await turn_task
            if turn_res.bypassed:
                print(f"[BYPASS:{turn_res.deterministic_action}] ({turn_res.decision.latency_ms:.2f} ms)")
                continue
            print()

            while pending_interrupt is not None:
                inj_text = pending_interrupt
                pending_interrupt = None
                if inj_text in ("/bye", "/quit", "/exit") or is_goodbye_utterance(inj_text):
                    print("wingman> Going dormant. Models unloaded.")
                    return 0
                if inj_text == "/stats":
                    print(f"[stats] epoch={orch.session.generation_epoch} ctx={orch.engine.state.context_tokens}")
                    break

                prior_spoken = turn_res.outcome.spoken_text if turn_res.outcome else ""
                sys.stdout.write("wingman[INT]> ")
                sys.stdout.flush()
                turn_res = await orch.continue_after_interrupt(
                    inj_text,
                    prior_spoken_prefix=prior_spoken,
                    on_delta=on_delta,
                    on_tool_result=on_tool_result,
                )
                if turn_res.bypassed and turn_res.deterministic_action in (
                    DeterministicAction.STOP_CONTINUOUS,
                    DeterministicAction.CANCEL_ACTIVE,
                ):
                    print(f"[INTERRUPTED:{turn_res.deterministic_action}]")
                    break
                print()

            if turn_res.outcome is not None:
                pressure = evaluate_context_pressure(
                    orch.engine.state.context_tokens,
                    max_tokens=cfg.inference.max_context_tokens,
                    trigger_tokens=cfg.inference.compaction_trigger_tokens,
                )
                print(
                    f"  [route={turn_res.decision.outcome.value} {turn_res.decision.latency_ms:.1f}ms | "
                    f"prefill={turn_res.outcome.prefill_ms:.1f}ms | "
                    f"decode={turn_res.outcome.decode_tps:.1f} tok/s | "
                    f"ctx={orch.engine.state.context_tokens}/{cfg.inference.max_context_tokens} | "
                    f"mem={orch.engine.backend.active_memory_mb:.1f}MB]"
                )
                if pressure.should_compact:
                    print("  [compaction] Context threshold reached — compacting...")
                    c_res = await orch.engine.compact_context()
                    print(f"  [compaction] {c_res['before_tokens']} -> {c_res['after_tokens']} tok")
    finally:
        await orch.shutdown()

    return 0


async def _run_voice(args: argparse.Namespace) -> int:
    from wingman.audio.voice_loop import VoiceCallbacks, VoiceLoop

    cfg = WingmanConfig.load()
    if args.model:
        cfg.inference.model_path = args.model
    if args.no_router:
        cfg.router.enabled = False

    orch = TurnOrchestrator(cfg)
    print("Wingman Voice (Phase 3 full-duplex) — warming up models...")
    warm = await orch.startup()
    print(f"  Core ready (mem={warm['active_memory_mb']:.1f} MB). Listening... Say 'goodbye' to sleep.")

    loop_runner = VoiceLoop(
        orch,
        cfg.audio,
        callbacks=VoiceCallbacks(
            on_partial=lambda txt: sys.stdout.write(f"\r[hearing] {txt[:72]:<72}") or sys.stdout.flush(),
            on_chunk=lambda c: print(f"\n[chunk:{c.reason}] {c.text!r}"),
            on_barge_in=lambda p: print(f"\n[barge-in] interrupted after {p!r}"),
            on_spoken_phrase=lambda s: print(f"wingman> {s}"),
        ),
    )
    try:
        await loop_runner.run()
    finally:
        await orch.shutdown()
    return 0


async def _run_daemon(args: argparse.Namespace) -> int:
    import signal

    from wingman.runtime.daemon import WingmanDaemon

    cfg = WingmanConfig.load()
    if args.model:
        cfg.inference.model_path = args.model
    daemon = WingmanDaemon(cfg)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, daemon.request_shutdown)

    print(f"wingmand listening on {cfg.paths.socket_path}")
    await daemon.run_forever(warmup=not args.no_warmup)
    return 0


def _run_doctor() -> int:
    cfg = WingmanConfig.load()
    resolved = resolve_lfm3_model_path(cfg.inference.model_path)
    print(f"WINGMAN_HOME: {cfg.paths.home}")
    print(f"Configured model: {cfg.inference.model_path}")
    print(f"Resolved model:   {resolved} (exists={Path(resolved).exists()})")
    print(f"Router model:     {cfg.inference.router_model}")
    for mod in ("mlx.core", "mlx_vlm", "laya_mlx"):
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "ok")
            print(f"  {mod}: {ver}")
        except Exception as exc:
            print(f"  {mod}: MISSING ({exc})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wingman", description="Wingman local personal intelligence runtime")
    sub = parser.add_subparsers(dest="command", required=True)

    chat_p = sub.add_parser("chat", help="Launch interactive text-mode Cabin")
    chat_p.add_argument("--model", default=None, help="Override LFM3 model path or HF repo")
    chat_p.add_argument("--strategy", choices=["strategy_a", "strategy_b"], default=None)
    chat_p.add_argument("--no-router", action="store_true", help="Disable laya-mlx router")

    bench_p = sub.add_parser("bench", help="Run Wingman benchmarks")
    bench_p.add_argument("suite", choices=["phase0"], help="Benchmark suite to execute")
    bench_p.add_argument("--model", default=None, help="Override model path")

    voice_p = sub.add_parser("voice", help="Launch full-duplex voice mode (Silero + Parakeet + Kokoro)")
    voice_p.add_argument("--model", default=None, help="Override LFM3 model path")
    voice_p.add_argument("--no-router", action="store_true", help="Disable laya-mlx router")

    daemon_p = sub.add_parser("daemon", help="Run wingmand UDS IPC daemon for Wingman.app")
    daemon_p.add_argument("--model", default=None, help="Override LFM3 model path")
    daemon_p.add_argument("--no-warmup", action="store_true", help="Start dormant until woken over IPC")

    sub.add_parser("doctor", help="Check local MLX, LFM3, and laya-mlx environment")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _run_doctor()
    if args.command == "chat":
        return asyncio.run(_run_chat(args))
    if args.command == "voice":
        return asyncio.run(_run_voice(args))
    if args.command == "daemon":
        return asyncio.run(_run_daemon(args))
    if args.command == "bench" and args.suite == "phase0":
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from benchmarks.phase0.run_phase0 import run_suite

        return asyncio.run(run_suite(model_path=args.model))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
