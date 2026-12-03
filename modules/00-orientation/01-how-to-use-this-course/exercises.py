"""00.01 exercises: warm-up Python on course data. Run the checks with:

    uv run pytest modules/00-orientation/01-how-to-use-this-course --target=exercises

Replace each `raise NotImplementedError` with your code. Reference answers live in
solutions/exercises.py; try first, then compare.
"""


# Exercise 1 (easy)
def parse_lesson_id(lesson_id: str) -> tuple[int, int]:
    """Turn a lesson ID like "06.01" into (6, 1).

    Raise ValueError for anything that is not two digits, a dot, two digits ("6.1", "06-01").
    Hint: str.split, str.isdigit, len.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def next_lesson(all_ids: list[str], completed: set[str]) -> str | None:
    """Return the first lesson, in course order, that is not in `completed`.

    `all_ids` may be in any order. Return None when everything is done.
    Example: next_lesson(["01.02", "00.01", "01.01"], {"00.01"}) == "01.01"
    Hint: sorted(..., key=parse_lesson_id).
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def finish_weeks(hours_by_module: dict[str, float], hours_per_week: float) -> dict[str, int]:
    """For each module (in the dict's order), return the study week in which you finish it.

    Weeks are numbered from 1. Study hours carry over: a module that ends exactly at the end
    of week 2 finishes in week 2, not week 3.
    Example: finish_weeks({"00": 1, "01": 10, "02": 8}, 6) == {"00": 1, "01": 2, "02": 4}
    Raise ValueError if hours_per_week is not positive.
    Hint: keep a running total; math.ceil.
    """
    raise NotImplementedError("TODO: exercise 3")
