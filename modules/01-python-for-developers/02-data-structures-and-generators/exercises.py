"""01.02 exercises: containers, comprehensions, generators. Run the checks with:

    uv run pytest modules/01-python-for-developers/02-data-structures-and-generators --target=exercises

A ticket is a dict[str, str] as produced by csv.DictReader (all values are strings).
"""

from collections.abc import Iterable, Iterator

Ticket = dict[str, str]


# Exercise 1 (easy)
def top_categories(tickets: Iterable[Ticket], n: int = 3) -> list[tuple[str, int]]:
    """The n most common categories as (category, count), most common first.
    Ties are broken alphabetically by category name.
    Hint: collections.Counter, then sort by (-count, name).
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def median_minutes_by(tickets: Iterable[Ticket], field: str) -> dict[str, float]:
    """Group tickets by `field` (e.g. "priority") and return the median
    `first_response_minutes` per group, keys sorted alphabetically.
    Hint: defaultdict(list), statistics.median, a dict comprehension.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def sliding_windows(items: Iterable[str], size: int, step: int = 1) -> Iterator[tuple[str, ...]]:
    """Yield overlapping windows of `size` items, moving `step` items each time, lazily.

    list(sliding_windows("abcde", 3)) == [("a","b","c"), ("b","c","d"), ("c","d","e")]
    list(sliding_windows("abcde", 2, step=2)) == [("a","b"), ("c","d")]
    If there are fewer than `size` items, yield nothing. Raise ValueError if size or step < 1.
    It must work on an infinite iterator (only consume what is needed).
    This is the core of overlapping text chunking in Module 06.
    Hint: collections.deque(maxlen=size).
    """
    raise NotImplementedError("TODO: exercise 3")
