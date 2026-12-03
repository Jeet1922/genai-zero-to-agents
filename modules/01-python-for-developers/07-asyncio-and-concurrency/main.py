"""01.07: asyncio and concurrency: threads vs. processes vs. async, and the GIL in practice.

Measures the same work done sequentially, with threads, with processes, and with asyncio, for a
CPU-bound task (hashing) and an I/O-bound task (simulated carrier-tracking API calls). Then
shows the asyncio tools later lessons use for parallel LLM and tool calls: gather, TaskGroup,
Semaphore (rate limiting), timeouts, and to_thread.

Run it with:
    uv run python modules/01-python-for-developers/07-asyncio-and-concurrency/main.py
    # or
    make run-lesson LESSON=01-python-for-developers/07-asyncio-and-concurrency
"""

import asyncio
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from common import run_main
from common.utils import banner, show, step, table

WORKERS = 4
IO_LATENCY_S = 0.2  # pretend each API call takes 200 ms
TRACKING_IDS = [f"1Z{n:06d}" for n in range(8)]


def cpu_task(rounds: int) -> int:
    """Pure-Python CPU work (no I/O, holds the GIL the whole time)."""
    value = 0
    for i in range(rounds):
        value = (value * 31 + i) % 1_000_003
    return value


def blocking_fetch(tracking_id: str) -> str:
    """A blocking I/O call, like a plain HTTP request. time.sleep releases the GIL."""
    time.sleep(IO_LATENCY_S)
    return f"{tracking_id}: in transit"


async def async_fetch(tracking_id: str) -> str:
    """The same call written for asyncio: `await` hands control back to the event loop."""
    await asyncio.sleep(IO_LATENCY_S)
    return f"{tracking_id}: in transit"


def timed(fn: Callable[[], object]) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


async def rate_limited(ids: list[str], limit: int) -> tuple[list[str], int]:
    """Run fetches concurrently but never more than `limit` at once. Returns results and peak."""
    semaphore = asyncio.Semaphore(limit)
    in_flight = peak = 0

    async def one(tracking_id: str) -> str:
        nonlocal in_flight, peak
        async with semaphore:  # waits here while `limit` calls are already running
            in_flight += 1
            peak = max(peak, in_flight)
            try:
                return await async_fetch(tracking_id)
            finally:
                in_flight -= 1

    results = await asyncio.gather(*(one(i) for i in ids))
    return list(results), peak


async def async_demos() -> None:
    step(3, "asyncio.gather keeps input order, whatever finishes first")
    start = time.perf_counter()
    results = await asyncio.gather(*(async_fetch(i) for i in TRACKING_IDS[:3]))
    show("results", results)
    show("elapsed", f"{time.perf_counter() - start:.2f} s for 3 calls")

    step(4, "TaskGroup: if one task fails, the others are cancelled")

    async def failing(tracking_id: str) -> str:
        await asyncio.sleep(0.05)
        raise ConnectionError(f"{tracking_id}: carrier API unavailable")

    try:
        async with asyncio.TaskGroup() as group:
            slow = group.create_task(async_fetch("1Z000100"))
            group.create_task(failing("1Z000101"))
    except* ConnectionError as errors:  # except* handles ExceptionGroup members
        show("caught", [str(e) for e in errors.exceptions])
        show("slow task cancelled?", slow.cancelled())

    step(5, "Semaphore: cap concurrency (provider rate limits)")
    start = time.perf_counter()
    results, peak = await rate_limited(TRACKING_IDS, limit=3)
    show("calls / peak in flight", f"{len(results)} / {peak}")
    show("elapsed", f"{time.perf_counter() - start:.2f} s (ceil(8/3) = 3 waves x 0.2 s)")

    step(6, "Timeouts and running blocking code from async")
    try:
        async with asyncio.timeout(0.1):
            await async_fetch("1Z000200")
    except TimeoutError:
        show("asyncio.timeout(0.1)", "TimeoutError after 0.1 s")
    result = await asyncio.to_thread(blocking_fetch, "1Z000201")  # don't block the loop
    show("asyncio.to_thread", result)


def main(include_processes: bool = True) -> None:
    banner("01.07 asyncio and concurrency")
    show("CPU cores", os.cpu_count())
    show("GIL enabled", getattr(sys, "_is_gil_enabled", lambda: True)())

    step(1, f"CPU-bound: 4 x cpu_task, {WORKERS} workers")
    rounds = 2_000_000
    rows = [["sequential", f"{timed(lambda: [cpu_task(rounds) for _ in range(4)]):.2f}"]]
    with ThreadPoolExecutor(WORKERS) as pool:
        rows.append(["threads", f"{timed(lambda: list(pool.map(cpu_task, [rounds] * 4))):.2f}"])
    if include_processes:
        with ProcessPoolExecutor(WORKERS) as procs:
            procs.submit(cpu_task, 1).result()  # start the workers before timing
            rows.append(
                ["processes", f"{timed(lambda: list(procs.map(cpu_task, [rounds] * 4))):.2f}"]
            )
    table(["approach", "seconds"], rows)
    print("  Threads don't speed up pure-Python CPU work: one thread holds the GIL at a time.")

    step(2, f"I/O-bound: {len(TRACKING_IDS)} tracking lookups, {IO_LATENCY_S}s each")
    rows = [["sequential", f"{timed(lambda: [blocking_fetch(i) for i in TRACKING_IDS]):.2f}"]]
    with ThreadPoolExecutor(len(TRACKING_IDS)) as pool:
        rows.append(
            ["threads", f"{timed(lambda: list(pool.map(blocking_fetch, TRACKING_IDS))):.2f}"]
        )

    async def all_async() -> list[str]:
        return list(await asyncio.gather(*(async_fetch(i) for i in TRACKING_IDS)))

    rows.append(["asyncio", f"{timed(lambda: asyncio.run(all_async())):.2f}"])
    table(["approach", "seconds"], rows)
    print("  Waiting on I/O releases the GIL, so threads and asyncio both overlap the waits.")

    asyncio.run(async_demos())


if __name__ == "__main__":
    run_main(main)
