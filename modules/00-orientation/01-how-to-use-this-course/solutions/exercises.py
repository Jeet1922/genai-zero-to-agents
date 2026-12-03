"""Reference solutions for 00.01."""

import math


def parse_lesson_id(lesson_id: str) -> tuple[int, int]:
    parts = lesson_id.split(".")
    if len(parts) != 2 or not all(len(p) == 2 and p.isdigit() for p in parts):
        raise ValueError(f"Expected a lesson ID like '06.01', got {lesson_id!r}")
    return int(parts[0]), int(parts[1])


def next_lesson(all_ids: list[str], completed: set[str]) -> str | None:
    for lesson_id in sorted(all_ids, key=parse_lesson_id):
        if lesson_id not in completed:
            return lesson_id
    return None


def finish_weeks(hours_by_module: dict[str, float], hours_per_week: float) -> dict[str, int]:
    if hours_per_week <= 0:
        raise ValueError("hours_per_week must be positive")
    finished: dict[str, int] = {}
    running_total = 0.0
    for module, hours in hours_by_module.items():
        running_total += hours
        finished[module] = max(1, math.ceil(running_total / hours_per_week))
    return finished
