"""Reference solutions for 00.03."""

import shutil
from collections.abc import Callable
from typing import NamedTuple

from scripts.doctor import CheckResult

GB = 1024**3
ORDER = {"FAIL": 0, "WARN": 1, "PASS": 2}


class DiskUsage(NamedTuple):
    total: int
    used: int
    free: int


def count_by_status(results: list[CheckResult]) -> dict[str, int]:
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for result in results:
        counts[result.status] += 1
    return counts


def check_free_disk(
    path: str = ".",
    min_gb: float = 10.0,
    usage: Callable[[str], DiskUsage] = shutil.disk_usage,
) -> CheckResult:
    free_gb = usage(path).free / GB
    detail = f"{free_gb:.1f} GB free"
    if free_gb >= min_gb:
        return CheckResult("Free disk", "PASS", detail)
    return CheckResult(
        "Free disk",
        "WARN",
        f"{detail} (course recommends {min_gb:g} GB)",
        "Free up space: old Ollama models (ollama rm <model>), Docker images.",
    )


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def to_markdown(results: list[CheckResult]) -> str:
    lines = ["| Status | Check | Detail | Fix |", "|---|---|---|---|"]
    # sorted() is stable, so the original order is kept within each status.
    for r in sorted(results, key=lambda r: ORDER[r.status]):
        fix = "" if r.status == "PASS" else r.fix
        lines.append(f"| {r.status} | {_cell(r.name)} | {_cell(r.detail)} | {_cell(fix)} |")
    return "\n".join(lines) + "\n"
