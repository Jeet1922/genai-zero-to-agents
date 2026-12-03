"""04.03 exercises: working with token streams. Run the checks with:

uv run pytest modules/04-llm-apis/03-streaming --target=exercises
"""

from collections.abc import Callable, Iterable, Iterator


# Exercise 1 (easy)
def collect(chunks: Iterable[str]) -> tuple[str, int]:
    """Return (full text, number of non-empty chunks)."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def measure(chunks: Iterable[str], clock: Callable[[], float]) -> dict[str, float]:
    """Consume the stream and return {"ttft": ..., "total": ..., "chunks": ...}: seconds from the
    first clock() reading (taken BEFORE pulling the first chunk) to the first non-empty chunk,
    to the end of the stream, and the count of non-empty chunks (as a float). An empty stream has
    ttft == total. The clock is injected so tests can control time.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def stop_at(chunks: Iterable[str], stops: list[str]) -> Iterator[str]:
    """Pass chunks through until any stop sequence appears, then end the stream. Never emit
    the stop sequence itself or anything after it. Stop sequences may be split across chunks
    ("<EN" + "D>"), so hold back just enough text to be sure; emit as early as possible
    otherwise. "".join(stop_at(...)) must equal the text before the first stop.
    """
    raise NotImplementedError("TODO: exercise 3")
