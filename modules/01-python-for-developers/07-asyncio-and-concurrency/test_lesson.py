import asyncio
import time
from types import ModuleType

import pytest


def test_cpu_task_is_deterministic(lesson):
    m = lesson("main.py")
    assert m.cpu_task(1000) == m.cpu_task(1000)


async def test_rate_limited_respects_limit(lesson):
    m = lesson("main.py")
    results, peak = await m.rate_limited(m.TRACKING_IDS, limit=3)
    assert len(results) == 8 and peak == 3


def test_main_runs_without_process_pool(lesson, capsys):
    lesson("main.py").main(include_processes=False)
    out = capsys.readouterr().out
    assert "[Step 6]" in out and "TimeoutError after 0.1 s" in out


async def test_fetch_all_keeps_order_and_overlaps(exercises: ModuleType):
    async def fetch(tracking_id: str) -> str:
        await asyncio.sleep(0.1 if tracking_id == "a" else 0.01)
        return tracking_id.upper()

    start = time.perf_counter()
    assert await exercises.fetch_all(["a", "b", "c"], fetch) == ["A", "B", "C"]
    assert time.perf_counter() - start < 0.25


async def test_bounded_map(exercises: ModuleType):
    in_flight = peak = 0

    async def work(n: int) -> int:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return n * 10

    assert await exercises.bounded_map(work, list(range(10)), limit=4) == [
        n * 10 for n in range(10)
    ]
    assert peak == 4
    with pytest.raises(ValueError):
        await exercises.bounded_map(work, [1], limit=0)


async def test_first_success_returns_fastest_success(exercises: ModuleType):
    cancelled: list[str] = []

    def make(name: str, delay: float, fail: bool = False):
        async def call() -> str:
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                cancelled.append(name)
                raise
            if fail:
                raise ConnectionError(name)
            return name

        return call

    result = await exercises.first_success(
        [make("fails-fast", 0.01, fail=True), make("primary", 0.05), make("slow", 1.0)], timeout=2
    )
    assert result == "primary"
    assert cancelled == ["slow"]


async def test_first_success_errors_and_timeout(exercises: ModuleType):
    async def boom_a() -> str:
        await asyncio.sleep(0.01)
        raise ValueError("a")

    async def boom_b() -> str:
        await asyncio.sleep(0.03)
        raise KeyError("b")

    with pytest.raises(KeyError):
        await exercises.first_success([boom_a, boom_b], timeout=1)

    async def forever() -> str:
        await asyncio.sleep(10)
        return "never"

    start = time.perf_counter()
    with pytest.raises(TimeoutError):
        await exercises.first_success([forever, forever], timeout=0.05)
    assert time.perf_counter() - start < 0.5
