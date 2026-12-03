"""01.03 exercises: closures, decorators, context managers. Run the checks with:

uv run pytest modules/01-python-for-developers/03-functions-decorators-context-managers --target=exercises
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


# Exercise 1 (easy)
def make_id_generator(prefix: str, start: int = 1) -> Callable[[], str]:
    """Return a function that produces "T-0001", "T-0002", ... on successive calls.

    gen = make_id_generator("T-");  gen() == "T-0001";  gen() == "T-0002"
    Numbers are zero-padded to 4 digits. Two generators must not share a counter.
    Hint: a closure and `nonlocal`.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def memoize(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator that caches results by positional arguments (all hashable).

    The wrapper must expose `wrapper.hits` and `wrapper.misses` counters (ints), and keep
    the wrapped function's __name__ (functools.wraps). Keyword arguments are not supported:
    raise TypeError if any are passed.
    (In real code use functools.lru_cache or functools.cache; this is to see how they work.)
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
@contextmanager
def collect_errors(*kinds: type[Exception]) -> Iterator[list[Exception]]:
    """A context manager that yields a list and *suppresses* exceptions of the given kinds,
    appending them to that list. Other exceptions propagate unchanged.

        with collect_errors(ValueError) as errors:
            int("not a number")
        # execution continues here; errors == [ValueError(...)]

    With no kinds given, suppress nothing.
    Hint: try / except kinds / yield inside @contextmanager.
    """
    raise NotImplementedError("TODO: exercise 3")
