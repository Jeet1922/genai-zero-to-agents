"""Reference solutions for 06.05."""

import re
from collections import defaultdict
from collections.abc import Callable, Sequence

BULLET = re.compile(r"^\s*(?:[-*•]+\s*|\(?\d+[.):]\s+)")
QUOTES = "\"'“”‘’`"


def parse_lines(reply: str, max_items: int) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for line in reply.splitlines():
        line = BULLET.sub("", line.strip()).strip().strip(QUOTES).strip()
        if not line or line.endswith(":") or line.lower() in seen:
            continue
        seen.add(line.lower())
        items.append(line)
        if len(items) >= max_items:
            break
    return items


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    fused: dict[str, float] = defaultdict(float)
    for ranked in rankings:
        seen: set[str] = set()
        for rank, item in enumerate(ranked, start=1):
            if item in seen:
                continue
            seen.add(item)
            fused[item] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


def multi_query_search(
    question: str,
    generate: Callable[[str], list[str]],
    search: Callable[[str, int], list[str]],
    k: int,
) -> list[str]:
    queries = [question]
    seen = {question.strip().lower()}
    for phrasing in generate(question):
        key = phrasing.strip().lower()
        if key and key not in seen:
            seen.add(key)
            queries.append(phrasing.strip())
    fused = rrf([search(q, k) for q in queries])
    return [item for item, _ in fused[:k]]
