"""01.02: Core data structures, comprehensions, iterators, and generators.

Works through data/support_tickets.csv (500 tickets): the four built-in containers,
comprehensions, collections helpers (Counter, defaultdict, deque), the iterator protocol,
and a lazy generator pipeline whose memory use is measured against loading everything.

Run it with:
    uv run python modules/01-python-for-developers/02-data-structures-and-generators/main.py
    # or
    make run-lesson LESSON=01-python-for-developers/02-data-structures-and-generators
"""

import csv
import itertools
import tracemalloc
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator
from pathlib import Path

from common import SetupError, run_main
from common.config import DATA_DIR
from common.utils import banner, show, step, table

TICKETS = DATA_DIR / "support_tickets.csv"
Ticket = dict[str, str]


def read_tickets(path: Path = TICKETS) -> Iterator[Ticket]:
    """A generator: yields one row at a time, so the whole file is never in memory."""
    if not path.exists():
        raise SetupError(
            f"{path} is missing.", "Regenerate it: uv run python scripts/build_support_tickets.py"
        )
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)  # the file closes when the generator finishes


def only(tickets: Iterable[Ticket], **wanted: str) -> Iterator[Ticket]:
    """Generator stage: keep rows whose fields match, e.g. only(rows, priority="urgent")."""
    return (t for t in tickets if all(t[k] == v for k, v in wanted.items()))


class Countdown:
    """The iterator protocol by hand: __iter__ returns self, __next__ raises StopIteration."""

    def __init__(self, start: int) -> None:
        self.current = start

    def __iter__(self) -> "Countdown":
        return self

    def __next__(self) -> int:
        if self.current <= 0:
            raise StopIteration
        self.current -= 1
        return self.current + 1


def peak_kib(func: object) -> float:
    """Peak memory (KiB) allocated while calling func(); tracemalloc traces Python allocations."""
    tracemalloc.start()
    func()  # type: ignore[operator]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024


def main() -> None:
    banner("01.02 Data structures, comprehensions, iterators, generators")

    step(1, "The four workhorse containers")
    first = next(read_tickets())  # next() pulls one item from any iterator
    show("dict (a CSV row)", {k: first[k] for k in ("ticket_id", "category", "priority")})
    show("list (ordered, mutable)", ["low", "medium", "high", "urgent"])
    show("tuple (fixed record)", ("T-10001", "returns", 325))
    show("set (unique, fast `in`)", sorted(set(["chat", "email", "chat", "phone"])))
    ticket_id, created_at, *rest = first.values()  # unpacking with a "rest" catch-all
    show("unpacked id, created_at", (ticket_id, created_at))
    show("remaining fields", len(rest))

    step(2, "Comprehensions: build containers declaratively")
    rows = list(read_tickets())
    urgent_ids = [t["ticket_id"] for t in rows if t["priority"] == "urgent"]
    channels = {t["channel"] for t in rows}
    minutes_by_id = {t["ticket_id"]: int(t["first_response_minutes"]) for t in rows}
    show("urgent tickets (list)", f"{len(urgent_ids)}, first 3: {urgent_ids[:3]}")
    show("channels (set)", sorted(channels))
    show("minutes_by_id['T-10002']", minutes_by_id["T-10002"])

    step(3, "collections: Counter, defaultdict, deque")
    by_category = Counter(t["category"] for t in rows)
    table(["category", "tickets"], by_category.most_common())
    ids_by_priority: defaultdict[str, list[str]] = defaultdict(list)
    for t in rows:
        ids_by_priority[t["priority"]].append(t["ticket_id"])  # no "if key not in" dance
    show("priorities seen", {k: len(v) for k, v in sorted(ids_by_priority.items())})
    recent: deque[str] = deque(maxlen=3)  # keeps only the last 3 items, O(1) appends
    for t in rows:
        recent.append(t["ticket_id"])
    show("last 3 tickets (deque)", list(recent))

    step(4, "The iterator protocol")
    show("list(Countdown(3))", list(Countdown(3)))
    it = iter(["a", "b"])
    show("next(it), next(it)", (next(it), next(it)))
    show("next(it, 'done')", next(it, "done"))

    step(5, "A lazy generator pipeline")
    pipeline = only(read_tickets(), category="product_defect", priority="urgent")
    subjects = (t["subject"] for t in pipeline)  # nothing has been read from disk yet
    show("first 3 urgent defect subjects", list(itertools.islice(subjects, 3)))

    step(6, "Batching for later lessons (embedding and API calls go in batches)")
    batch_sizes = [len(b) for b in itertools.batched(read_tickets(), 64)]
    show("itertools.batched(rows, 64) sizes", batch_sizes)

    step(7, "Memory: materialize a list vs. stream with a generator")
    list_kib = peak_kib(lambda: sum(len(t["body"]) for t in list(read_tickets())))
    gen_kib = peak_kib(lambda: sum(len(t["body"]) for t in read_tickets()))
    show("peak with list(...)", f"{list_kib:,.0f} KiB")
    show("peak with generator", f"{gen_kib:,.0f} KiB")
    show("ratio", f"{list_kib / gen_kib:.0f}x less memory when streaming")


if __name__ == "__main__":
    run_main(main)
