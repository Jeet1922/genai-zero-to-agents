"""01.07 exercises: async patterns used for parallel LLM and tool calls. Run the checks with:

uv run pytest modules/01-python-for-developers/07-asyncio-and-concurrency --target=exercises
"""

from collections.abc import Awaitable, Callable, Sequence


# Exercise 1 (easy)
async def fetch_all[R](ids: Sequence[str], fetch: Callable[[str], Awaitable[R]]) -> list[R]:
    """Call `fetch(id)` for every id concurrently and return results in the same order as ids.
    Hint: asyncio.gather.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
async def bounded_map[T, R](
    func: Callable[[T], Awaitable[R]], items: Sequence[T], limit: int
) -> list[R]:
    """Like fetch_all, but at most `limit` calls may be running at any moment.
    Results keep input order. Raise ValueError if limit < 1.
    Hint: asyncio.Semaphore and `async with`.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
async def first_success[R](factories: Sequence[Callable[[], Awaitable[R]]], timeout: float) -> R:
    """Start every factory() at once (e.g. the same prompt to two providers) and return the
    result of the first one that finishes WITHOUT raising. Cancel the rest as soon as you have it.

    - If every call raises, re-raise the exception from the call that failed last.
    - If nothing succeeds within `timeout` seconds, cancel everything and raise TimeoutError.
    - Leave no task running when the function returns or raises.
    Hint: asyncio.create_task, asyncio.wait(..., return_when=FIRST_COMPLETED), task.cancel().
    """
    raise NotImplementedError("TODO: exercise 3")
