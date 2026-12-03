"""Reference solutions for 04.03."""

from collections.abc import Callable, Iterable, Iterator


def collect(chunks: Iterable[str]) -> tuple[str, int]:
    parts = [c for c in chunks if c]
    return "".join(parts), len(parts)


def measure(chunks: Iterable[str], clock: Callable[[], float]) -> dict[str, float]:
    start = clock()
    first: float | None = None
    count = 0
    for chunk in chunks:
        if chunk:
            count += 1
            if first is None:
                first = clock() - start
    total = clock() - start
    return {"ttft": total if first is None else first, "total": total, "chunks": float(count)}


def stop_at(chunks: Iterable[str], stops: list[str]) -> Iterator[str]:
    longest = max((len(s) for s in stops), default=0)
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        hits = [i for i in (buffer.find(s) for s in stops) if i != -1]
        if hits:
            if prefix := buffer[: min(hits)]:
                yield prefix
            return
        # Everything except the last (longest - 1) chars can't be the start of a stop sequence.
        safe = len(buffer) - (longest - 1) if longest else len(buffer)
        if safe > 0:
            yield buffer[:safe]
            buffer = buffer[safe:]
    if buffer:
        yield buffer
