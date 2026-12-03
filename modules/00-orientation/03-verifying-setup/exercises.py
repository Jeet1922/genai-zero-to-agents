"""00.03 exercises: write your own environment checks. Run the checks with:

    uv run pytest modules/00-orientation/03-verifying-setup --target=exercises

CheckResult is a frozen dataclass from scripts/doctor.py:
    CheckResult(name: str, status: "PASS" | "WARN" | "FAIL", detail: str, fix: str = "")
"""

import shutil
from collections.abc import Callable
from typing import NamedTuple

from scripts.doctor import CheckResult


class DiskUsage(NamedTuple):
    total: int
    used: int
    free: int


# Exercise 1 (easy)
def count_by_status(results: list[CheckResult]) -> dict[str, int]:
    """Return {"PASS": n, "WARN": n, "FAIL": n}. All three keys are always present."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def check_free_disk(
    path: str = ".",
    min_gb: float = 10.0,
    usage: Callable[[str], DiskUsage] = shutil.disk_usage,
) -> CheckResult:
    """Local models and Docker images need space. Return a CheckResult named "Free disk":

    - PASS when free space >= min_gb, detail like "52.3 GB free"
    - WARN when free space is below min_gb, with a fix suggesting what to delete
      (for example "Free up space: old Ollama models (ollama rm <model>), Docker images.")
    Use 1 GB = 1024**3 bytes and one decimal place in the detail.
    `usage` is injected so tests can fake the disk (dependency injection).
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def to_markdown(results: list[CheckResult]) -> str:
    """Render results as a Markdown table, worst first (FAIL, then WARN, then PASS),
    keeping the original order within each status:

        | Status | Check | Detail | Fix |
        |---|---|---|---|
        | FAIL | Core packages | missing: httpx2 | Run 'make setup'. |

    Escape any "|" inside cells as "\\|" so the table does not break.
    PASS rows have an empty Fix cell. End the string with a newline.
    """
    raise NotImplementedError("TODO: exercise 3")
