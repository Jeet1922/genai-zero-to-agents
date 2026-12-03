"""Reference solutions for 01.03."""

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


def make_id_generator(prefix: str, start: int = 1) -> Callable[[], str]:
    counter = start - 1

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}{counter:04d}"

    return next_id


def memoize(func: Callable[..., Any]) -> Callable[..., Any]:
    cache: dict[tuple[Any, ...], Any] = {}

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if kwargs:
            raise TypeError("memoize supports positional arguments only")
        if args in cache:
            wrapper.hits += 1  # type: ignore[attr-defined]
            return cache[args]
        wrapper.misses += 1  # type: ignore[attr-defined]
        cache[args] = func(*args)
        return cache[args]

    wrapper.hits = 0  # type: ignore[attr-defined]
    wrapper.misses = 0  # type: ignore[attr-defined]
    return wrapper


@contextmanager
def collect_errors(*kinds: type[Exception]) -> Iterator[list[Exception]]:
    errors: list[Exception] = []
    try:
        yield errors
    except kinds as err:  # an empty tuple catches nothing
        errors.append(err)
