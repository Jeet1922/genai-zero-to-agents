"""01.03: Functions, closures, decorators, and context managers.

Wraps a flaky (simulated) carrier rate API with the same tools later lessons use around LLM
calls: keyword-only arguments, closures, a `@timed` decorator, a configurable `@retry`
decorator with exponential backoff, and context managers for timing and temporary settings.

Run it with:
    uv run python modules/01-python-for-developers/03-functions-decorators-context-managers/main.py
    # or
    make run-lesson LESSON=01-python-for-developers/03-functions-decorators-context-managers
"""

import functools
import os
import random
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from common import run_main
from common.utils import banner, show, step


# --- 1. Parameters -------------------------------------------------------------------------
def shipping_quote(weight_kg: float, /, zone: str, *, express: bool = False) -> float:
    """`/` marks positional-only parameters; `*` marks keyword-only ones."""
    base = {"domestic": 6.0, "international": 19.0}[zone]
    price = base + 1.75 * weight_kg
    return round(price * (1.8 if express else 1.0), 2)


def log_event(event: str, *args: object, **fields: object) -> str:
    """*args gathers extra positional arguments (a tuple); **fields extra keywords (a dict)."""
    extras = " ".join(map(str, args))
    pairs = " ".join(f"{k}={v}" for k, v in sorted(fields.items()))
    return f"{event} {extras} {pairs}".strip()


# --- 2. Closures -----------------------------------------------------------------------------
def make_rate_limiter(max_calls: int) -> Callable[[], bool]:
    """Returns a function that remembers `calls` between invocations (a closure)."""
    calls = 0

    def allow() -> bool:
        nonlocal calls  # rebind the variable from the enclosing scope
        calls += 1
        return calls <= max_calls

    return allow


# --- 3. Decorators ---------------------------------------------------------------------------
def timed[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Decorator: print how long each call took. functools.wraps keeps the name and docstring."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            print(f"    [timed] {func.__name__} took {(time.perf_counter() - start) * 1000:.1f} ms")

    return wrapper


def retry[**P, R](
    attempts: int = 3,
    *,
    on: tuple[type[BaseException], ...] = (ConnectionError, TimeoutError),
    base_delay: float = 0.05,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator factory: retry the wrapped call on the given exceptions, with exponential backoff.

    `@retry(attempts=4)` calls retry(...) first; the result is the actual decorator.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except on as err:
                    if attempt == attempts:
                        raise
                    delay = base_delay * 2 ** (attempt - 1)
                    print(f"    [retry] attempt {attempt} failed ({err}); waiting {delay:.2f}s")
                    sleep(delay)
            raise AssertionError("unreachable")

        return wrapper

    return decorator


class FlakyCarrierAPI:
    """Stands in for an unreliable upstream service: fails a fixed share of calls."""

    def __init__(self, failure_rate: float, seed: int) -> None:
        self.failure_rate = failure_rate
        self.rng = random.Random(seed)
        self.calls = 0

    def rate(self, zone: str) -> float:
        self.calls += 1
        time.sleep(0.01)  # pretend network latency
        if self.rng.random() < self.failure_rate:
            raise ConnectionError("carrier API reset the connection")
        return {"domestic": 6.0, "international": 19.0}[zone]


# --- 4. Context managers ---------------------------------------------------------------------
@contextmanager
def temporary_env(**values: str) -> Iterator[None]:
    """Set environment variables inside a `with` block and always restore them afterwards."""
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


class CallBudget:
    """Class-based context manager: __enter__ / __exit__. Counts calls and enforces a budget."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0

    def __enter__(self) -> "CallBudget":
        return self

    def spend(self) -> None:
        self.used += 1
        if self.used > self.limit:
            raise RuntimeError(f"budget of {self.limit} calls exceeded")

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any
    ) -> bool:
        error = exc_type.__name__ if exc_type else "none"
        print(f"    [budget] used {self.used}/{self.limit} calls; error: {error}")
        return exc_type is RuntimeError  # True suppresses the exception


def main() -> None:
    banner("01.03 Functions, closures, decorators, context managers")

    step(1, "Positional-only, keyword-only, *args and **kwargs")
    show("shipping_quote(2.5, 'domestic')", shipping_quote(2.5, "domestic"))
    show("... express=True", shipping_quote(2.5, zone="domestic", express=True))
    try:
        shipping_quote(2.5, "domestic", True)  # type: ignore[misc]
    except TypeError as err:
        show("express passed positionally", f"TypeError: {err}")
    show("log_event(...)", log_event("refund", "T-10042", amount=59.95, by="agent-7"))

    step(2, "Closures remember state")
    allow = make_rate_limiter(max_calls=2)
    show("three calls to allow()", [allow(), allow(), allow()])
    cells = [c.cell_contents for c in allow.__closure__ or ()]
    show("captured variables", dict(zip(allow.__code__.co_freevars, cells, strict=True)))

    step(3, "Decorators: @timed and @retry around a flaky API")
    api = FlakyCarrierAPI(failure_rate=0.5, seed=7)

    @timed
    @retry(attempts=5, base_delay=0.02)
    def get_rate(zone: str) -> float:
        """Fetch the carrier base rate for a zone."""
        return api.rate(zone)

    show("get_rate('international')", get_rate("international"))
    show("upstream calls made", api.calls)
    show("wrapped name and doc", (get_rate.__name__, get_rate.__doc__))

    always_down = FlakyCarrierAPI(failure_rate=1.0, seed=1)
    fragile = retry(attempts=3, base_delay=0.01)(always_down.rate)  # decorators are just calls
    try:
        fragile("domestic")
    except ConnectionError as err:
        show("after 3 attempts", f"gave up: {err}")

    step(4, "Context managers guarantee cleanup")
    show("GENAI_PROVIDER before", os.environ.get("GENAI_PROVIDER", "<unset>"))
    with temporary_env(GENAI_PROVIDER="anthropic"):
        show("inside with-block", os.environ["GENAI_PROVIDER"])
    show("GENAI_PROVIDER after", os.environ.get("GENAI_PROVIDER", "<unset>"))

    with CallBudget(limit=3) as budget:
        for _ in range(5):
            budget.spend()
    show("code after the with-block runs", "yes, the RuntimeError was suppressed")


if __name__ == "__main__":
    run_main(main)
