"""Reference solutions for 01.07."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence


async def fetch_all[R](ids: Sequence[str], fetch: Callable[[str], Awaitable[R]]) -> list[R]:
    return list(await asyncio.gather(*(fetch(i) for i in ids)))


async def bounded_map[T, R](
    func: Callable[[T], Awaitable[R]], items: Sequence[T], limit: int
) -> list[R]:
    if limit < 1:
        raise ValueError("limit must be >= 1")
    semaphore = asyncio.Semaphore(limit)

    async def run(item: T) -> R:
        async with semaphore:
            return await func(item)

    return list(await asyncio.gather(*(run(item) for item in items)))


async def first_success[R](factories: Sequence[Callable[[], Awaitable[R]]], timeout: float) -> R:
    async def call(factory: Callable[[], Awaitable[R]]) -> R:
        return await factory()

    pending: set[asyncio.Task[R]] = {asyncio.create_task(call(f)) for f in factories}
    last_error: BaseException | None = None
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    try:
        while pending:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(f"no success within {timeout}s")
            done, pending = await asyncio.wait(
                pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )
            if not done:
                raise TimeoutError(f"no success within {timeout}s")
            for task in done:
                if task.exception() is None:
                    return task.result()
                last_error = task.exception()
        assert last_error is not None
        raise last_error
    finally:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
