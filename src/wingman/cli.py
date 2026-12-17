"""Wingman CLI: interactive text-mode Cabin (`wingman chat`), benchmarks, and diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import queue
import sys
import threading
import time
from pathlib import Path

from wingman.config import WingmanConfig
from wingman.inference.compaction import evaluate_context_pressure
from wingman.inference.engine import InferenceEngine, StreamDelta, resolve_lfm3_model_path
from wingman.inference.router import DeterministicAction, ModeRouter, RouteOutcome
from wingman.runtime.bus import EventBus
from wingman.runtime.events import Event, EventType, Priority
from wingman.runtime.session import Session, is_goodbye_utterance

DEFAULT_SYSTEM_PROMPT = (
    "You are Wingman, a concise, responsive local personal intelligence assistant on macOS. "
    "You may receive mid-generation [EVENT: ...] interruptions from the user; immediately adapt "
    "to corrections or added constraints without repeating superseded steps. Keep spoken replies brief."
)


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
    cfg.paths.ensure_directories()

    bus = EventBus()
    session = Session(idle_unload_seconds=cfg.session.idle_unload_seconds)
    session.activate()

    router = ModeRouter(
        model_id=cfg.inference.router_model,
        enabled=cfg.router.enabled,
        deterministic_fast_path=cfg.router.deterministic_fast_path,
    )
    engine = InferenceEngine(cfg.inference)

    print("Wingman Cabin (Phase 0 text harness) — warming up MLX...")
    if router.enabled:
        r_ms = router.load()
        print(f"  laya-mlx router ready in {r_ms:.1f} ms")
    else:
        print("  ModeRouter disabled (defaulting to DIRECT)")

    warm = await engine.warmup(DEFAULT_SYSTEM_PROMPT)
    print(
        f"  LFM3 ready in {warm['load_ms']:.1f} ms "
        f"(shape warmup {warm['shape_warmup_ms']:.1f} ms, "
        f"base={int(warm['base_tokens'])} tok, mem={warm['active_memory_mb']:.1f} MB)"
    )
    print("Commands: /think <msg>, /direct <msg>, /compact, /stats, /bye. Type while streaming to interrupt.\n")

    line_queue: queue.Queue[str | None] = queue.Queue()
    _start_stdin_reader(line_queue)

    loop = asyncio.get_running_loop()

    async def read_next_line() -> str | None:
        return await loop.run_in_executor(None, line_queue.get)

    try:
        while True:
            sys.stdout.write("you> ")
            sys.stdout.flush()
            user_line = await read_next_line()
            if user_line is None:
                break
            text = user_line.strip()
            if not text:
                continue

            if text in ("/bye", "/quit", "/exit") or is_goodbye_utterance(text):
                session.enter_dormant()
                await engine.unload()
                router.unload()
                print("wingman> Going dormant. Models unloaded.")
                break

            if text == "/stats":
                pressure = evaluate_context_pressure(
                    engine.state.context_tokens,
                    max_tokens=cfg.inference.max_context_tokens,
                    trigger_tokens=cfg.inference.compaction_trigger_tokens,
                )
                print(
                    f"[stats] epoch={session.generation_epoch} "
                    f"ctx={engine.state.context_tokens}/{cfg.inference.max_context_tokens} "
                    f"({pressure.pressure.value}) compactions={engine.state.compaction_count} "
                    f"mem={engine.backend.active_memory_mb:.1f} MB"
                )
                continue

            if text == "/compact":
                res = await engine.compact_context()
                print(
                    f"[compact] {res['before_tokens']} -> {res['after_tokens']} tok "
                    f"(count={res['compaction_count']})"
                )
                continue

            forced_mode: str | None = None
            if text.startswith("/think "):
                forced_mode = "THINK"
                text = text[len("/think ") :].strip()
            elif text.startswith("/direct "):
                forced_mode = "DIRECT"
                text = text[len("/direct ") :].strip()

            await bus.publish(
                Event(
                    type=EventType.TEXT_INPUT,
                    source="cabin.cli",
                    session_id=session.session_id,
                    epoch=session.generation_epoch,
                    payload={"text": text},
                )
            )

            decision = router.route(text)
            if decision.outcome == RouteOutcome.BYPASS_DETERMINISTIC and forced_mode is None:
                session.bump_epoch()
                print(
                    f"wingman> [BYPASS:{decision.deterministic_action}] "
                    f"({decision.latency_ms:.2f} ms)"
                )
                continue

            mode = forced_mode or ("THINK" if decision.outcome == RouteOutcome.THINK else "DIRECT")
            session.touch()
            epoch = session.generation_epoch

            def on_delta(delta: StreamDelta) -> None:
                if delta.thinking_delta:
                    sys.stdout.write(f"\033[2m{delta.thinking_delta}\033[0m")
                    sys.stdout.flush()
                if delta.spoken_delta:
                    sys.stdout.write(delta.spoken_delta)
                    sys.stdout.flush()
                for tc in delta.tool_calls:
                    sys.stdout.write(f"\n[tool_call] {tc['name']}({tc['arguments']})\n")
                    sys.stdout.flush()

            sys.stdout.write(f"wingman[{mode}]> ")
            sys.stdout.flush()

            gen_task = asyncio.create_task(
                engine.generate_user_turn(text, mode=mode, epoch=epoch, on_delta=on_delta)
            )

            # Watch stdin concurrently so user can interrupt mid-generation!
            pending_interrupt: str | None = None
            while not gen_task.done():
                try:
                    maybe_line = line_queue.get_nowait()
                    if maybe_line is None:
                        engine.request_interrupt()
                        break
                    stripped = maybe_line.strip()
                    if stripped:
                        pending_interrupt = stripped
                        session.bump_epoch()
                        engine.request_interrupt()
                        await bus.publish(
                            Event(
                                type=EventType.USER_INTERRUPT,
                                source="cabin.cli",
                                session_id=session.session_id,
                                priority=Priority.P0_CRITICAL,
                                epoch=session.generation_epoch,
                                payload={"text": stripped},
                            )
                        )
                        break
                except queue.Empty:
                    await asyncio.sleep(0.015)

            outcome = await gen_task
            print()

            while pending_interrupt is not None:
                inj_text = pending_interrupt
                pending_interrupt = None
                if inj_text in ("/bye", "/quit", "/exit") or is_goodbye_utterance(inj_text):
                    session.enter_dormant()
                    await engine.unload()
                    router.unload()
                    print("wingman> Going dormant. Models unloaded.")
                    return 0
                if inj_text == "/stats":
                    pressure = evaluate_context_pressure(
                        engine.state.context_tokens,
                        max_tokens=cfg.inference.max_context_tokens,
                        trigger_tokens=cfg.inference.compaction_trigger_tokens,
                    )
                    print(
                        f"[stats] epoch={session.generation_epoch} "
                        f"ctx={engine.state.context_tokens}/{cfg.inference.max_context_tokens} "
                        f"({pressure.pressure.value}) compactions={engine.state.compaction_count} "
                        f"mem={engine.backend.active_memory_mb:.1f} MB"
                    )
                    break

                det = router.route(inj_text)
                if det.outcome == RouteOutcome.BYPASS_DETERMINISTIC and det.deterministic_action in (
                    DeterministicAction.STOP_CONTINUOUS,
                    DeterministicAction.CANCEL_ACTIVE,
                ):
                    print(f"wingman> [INTERRUPTED:{det.deterministic_action}]")
                    break

                inj_mode = "THINK" if det.outcome == RouteOutcome.THINK else "DIRECT"
                sys.stdout.write(f"wingman[INT->{inj_mode}]> ")
                sys.stdout.flush()
                gen_task = asyncio.create_task(
                    engine.inject_event_and_generate(
                        "USER_INTERRUPT",
                        inj_text,
                        mode=inj_mode,
                        epoch=session.generation_epoch,
                        prior_spoken_prefix=outcome.spoken_text,
                        on_delta=on_delta,
                    )
                )
                while not gen_task.done():
                    try:
                        maybe_line = line_queue.get_nowait()
                        if maybe_line and maybe_line.strip():
                            pending_interrupt = maybe_line.strip()
                            session.bump_epoch()
                            engine.request_interrupt()
                            break
                    except queue.Empty:
                        await asyncio.sleep(0.015)
                outcome = await gen_task
                print()

            pressure = evaluate_context_pressure(
                engine.state.context_tokens,
                max_tokens=cfg.inference.max_context_tokens,
                trigger_tokens=cfg.inference.compaction_trigger_tokens,
            )
            print(
                f"  [route={decision.outcome.value} {decision.latency_ms:.1f}ms | "
                f"prefill={outcome.prefill_ms:.1f}ms | "
                f"decode={outcome.decode_tps:.1f} tok/s | "
                f"ctx={engine.state.context_tokens}/{cfg.inference.max_context_tokens} | "
                f"mem={engine.backend.active_memory_mb:.1f}MB]"
            )
            if pressure.should_compact:
                print("  [compaction] Context threshold reached — compacting...")
                c_res = await engine.compact_context()
                print(f"  [compaction] {c_res['before_tokens']} -> {c_res['after_tokens']} tok")
    finally:
        engine.close()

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

    sub.add_parser("doctor", help="Check local MLX, LFM3, and laya-mlx environment")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _run_doctor()
    if args.command == "chat":
        return asyncio.run(_run_chat(args))
    if args.command == "bench" and args.suite == "phase0":
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from benchmarks.phase0.run_phase0 import run_suite

        return asyncio.run(run_suite(model_path=args.model))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
