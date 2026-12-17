"""Formal Phase 0 benchmark suite exercising InferenceEngine and ModeRouter."""

from __future__ import annotations

import asyncio
import statistics
import time

from wingman.config import WingmanConfig
from wingman.inference.engine import InferenceEngine
from wingman.inference.router import ModeRouter

SYSTEM_PROMPT = (
    "You are Wingman, a concise local assistant. "
    "Adapt immediately to [EVENT: USER_INTERRUPT] inputs."
)

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Open a macOS application.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Open a URL in the active browser.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
]


async def run_suite(*, model_path: str | None = None) -> int:
    cfg = WingmanConfig.load()
    if model_path:
        cfg.inference.model_path = model_path

    router = ModeRouter(model_id=cfg.inference.router_model)
    r_load_ms = router.load()
    router_lats = []
    for q in [
        "Open Google Classroom",
        "Scroll down",
        "Why did that click fail and how should we fix it?",
        "Stop",
    ]:
        dec = router.route(q)
        router_lats.append((q, dec.outcome.value, dec.latency_ms))

    engine = InferenceEngine(cfg.inference)
    try:
        warm = await engine.warmup(SYSTEM_PROMPT, tools=SAMPLE_TOOLS)
        print("=== Phase 0 Engine & Router Benchmark ===")
        print(f"Router load: {r_load_ms:.1f} ms")
        for q, out, ms in router_lats:
            print(f"  Route {ms:5.2f} ms -> {out:21s} | {q}")

        print(
            f"\nLFM3 warmup: load={warm['load_ms']:.1f} ms, "
            f"shape_warmup={warm['shape_warmup_ms']:.1f} ms, "
            f"mem={warm['active_memory_mb']:.1f} MB"
        )

        # Measure first-turn + live mid-generation interruption latency
        interrupt_latencies: list[float] = []
        for idx, (prompt, correction) in enumerate(
            [
                ("Open Safari and check Calculus III worksheets.", "Wait no, open Chrome and go to Classroom."),
                ("Explain OAuth refresh token rotation in detail.", "Actually stop and give me one sentence."),
            ]
        ):
            t_req = time.perf_counter()
            triggered = False

            def on_delta(delta, *, _idx=idx):
                nonlocal triggered, t_req
                if not triggered and len(delta.raw_piece) > 0 and engine.state.context_tokens > 0:
                    # Trigger interrupt after ~10 generated tokens via token count check
                    if on_delta.count >= 10:
                        triggered = True
                        t_req = time.perf_counter()
                        engine.request_interrupt()
                on_delta.count += 1

            on_delta.count = 0
            out1 = await engine.generate_user_turn(prompt, mode="DIRECT", epoch=idx, on_delta=on_delta)
            stop_ms = (time.perf_counter() - t_req) * 1000.0 if out1.interrupted else 0.0

            out2 = await engine.inject_event_and_generate(
                "USER_INTERRUPT",
                correction,
                mode="DIRECT",
                epoch=idx + 1,
                prior_spoken_prefix=out1.spoken_text,
            )
            total_int_ms = stop_ms + out2.prefill_ms
            interrupt_latencies.append(total_int_ms)
            print(
                f"\n[Interrupt Trial {idx+1}] interrupted={out1.interrupted} "
                f"stop={stop_ms:.2f} ms + inject={out2.prefill_ms:.2f} ms = {total_int_ms:.2f} ms"
            )
            print(f"  Partial ({out1.tokens_generated} tok): {out1.raw_text!r}")
            print(f"  Adapted ({out2.tokens_generated} tok): spoken={out2.spoken_text!r} tools={out2.tool_calls}")

        if interrupt_latencies:
            print(f"\nMedian interrupt->inject latency: {statistics.median(interrupt_latencies):.2f} ms")

        # Test compaction round-trip
        c_res = await engine.compact_context(active_constraints=["Do not modify database schema"])
        print(
            f"\n[Compaction] {c_res['before_tokens']} -> {c_res['after_tokens']} tok "
            f"(mem={engine.backend.active_memory_mb:.1f} MB)"
        )
    finally:
        engine.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_suite()))
