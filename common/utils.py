"""Small output helpers so every lesson prints clear, labeled, step-by-step output.

Output is plain text on purpose: it reads the same in a terminal, in CI logs, and when pasted
into a lesson README as the expected output.
"""

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

_WIDTH = 72


def banner(title: str) -> None:
    """Print a lesson title banner."""
    print("=" * _WIDTH)
    print(title)
    print("=" * _WIDTH)


def step(number: int, title: str) -> None:
    """Print a numbered step header, e.g. `[Step 2] Validate the payload`."""
    print(f"\n[Step {number}] {title}")
    print("-" * _WIDTH)


def show(label: str, value: object) -> None:
    """Print one labeled value, aligned for easy scanning."""
    print(f"  {label:<28} {value}")


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """Print a simple aligned text table."""
    cells = [[str(h) for h in headers], *[[str(c) for c in row] for row in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for index, row in enumerate(cells):
        print(("  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))).rstrip())
        if index == 0:
            print("  " + "  ".join("-" * w for w in widths))


@contextmanager
def timer(label: str) -> Iterator[None]:
    """Time a block and print how long it took in milliseconds."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        show(f"{label} took", f"{elapsed_ms:.1f} ms")
