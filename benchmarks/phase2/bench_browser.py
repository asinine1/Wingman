"""BrowserBackend workflow benchmark harness (Phase 2)."""

from __future__ import annotations

import asyncio
import statistics
import time

from wingman.skills.browser.backend import BrowserBackend, BrowserElement, BrowserObservation


class _ReferenceInMemoryBackend:
    """Reference baseline simulating minimal semantic observation overhead."""

    name = "reference_in_memory"

    def __init__(self) -> None:
        self._rev = 0
        self._url = "https://classroom.google.com"

    async def observe(self, scope: str | None = None) -> BrowserObservation:
        self._rev += 1
        return BrowserObservation(
            app_name="Chrome",
            title="Classroom",
            url=self._url,
            tab_id="1",
            state_rev=self._rev,
            elements=[
                BrowserElement(ref_id=21, role="button", label="To-do"),
                BrowserElement(ref_id=22, role="link", label="Calculus III"),
            ],
        )

    async def navigate(self, url: str) -> BrowserObservation:
        self._url = url
        return await self.observe()

    async def click(self, element_id: int) -> BrowserObservation:
        return await self.observe()

    async def type_text(self, element_id: int, text: str) -> BrowserObservation:
        return await self.observe()

    async def scroll(self, direction: str, amount: int = 400) -> BrowserObservation:
        return await self.observe()

    async def keypress(self, keys: str) -> BrowserObservation:
        return await self.observe()

    async def tabs(self) -> list[dict]:
        return [{"id": "1", "title": "Classroom"}]

    async def switch_tab(self, tab_id: str) -> BrowserObservation:
        return await self.observe()

    async def close(self) -> None:
        return None


async def benchmark_backend(backend: BrowserBackend, iterations: int = 10) -> dict[str, float]:
    latencies: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        obs = await backend.navigate("https://classroom.google.com")
        await backend.click(obs.elements[0].ref_id if obs.elements else 1)
        await backend.scroll("down", 300)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": statistics.median(latencies),
        "max_ms": max(latencies),
    }


async def main() -> int:
    backend = _ReferenceInMemoryBackend()
    res = await benchmark_backend(backend)
    print(f"Browser benchmark ({backend.name}): p50={res['p50_ms']:.3f} ms, max={res['max_ms']:.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
