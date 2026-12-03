"""Reference solutions for 01.02."""

import statistics
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator

Ticket = dict[str, str]


def top_categories(tickets: Iterable[Ticket], n: int = 3) -> list[tuple[str, int]]:
    counts = Counter(t["category"] for t in tickets)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]


def median_minutes_by(tickets: Iterable[Ticket], field: str) -> dict[str, float]:
    groups: defaultdict[str, list[int]] = defaultdict(list)
    for t in tickets:
        groups[t[field]].append(int(t["first_response_minutes"]))
    return {key: float(statistics.median(groups[key])) for key in sorted(groups)}


def sliding_windows(items: Iterable[str], size: int, step: int = 1) -> Iterator[tuple[str, ...]]:
    if size < 1 or step < 1:
        raise ValueError("size and step must be >= 1")
    window: deque[str] = deque(maxlen=size)
    since_last = step  # yield as soon as the first window is full
    for item in items:
        window.append(item)
        if len(window) < size:
            continue
        if since_last >= step:
            yield tuple(window)
            since_last = 0
        since_last += 1
