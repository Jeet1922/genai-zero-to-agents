"""01.01 exercises: references, mutation, and truthiness. Run the checks with:

uv run pytest modules/01-python-for-developers/01-pythons-mental-model --target=exercises
"""

from typing import Any


# Exercise 1 (easy)
def describe(value: object) -> str:
    """Return "<type name> (truthy)" or "<type name> (falsy)".

    describe([]) == "list (falsy)"
    describe("late") == "str (truthy)"
    describe(None) == "NoneType (falsy)"
    Hint: type(value).__name__ and bool(value).
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def add_note(note: str, notes: list[str] | None = None) -> list[str]:
    """Append `note` to `notes` and return the list.

    - Called without `notes`, every call must start from a NEW empty list
      (add_note("a") then add_note("b") returns ["b"], not ["a", "b"]).
    - Called with a list, append to THAT list (the caller sees the change).
    - Strip whitespace from the note and ignore notes that are empty after stripping.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def merge_tickets(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Return a NEW dict that merges `update` into `base`, without mutating either input.

    Rules, applied per key:
      - key only in one dict: take that value
      - both values are dicts: merge them recursively with these same rules
      - both values are lists: concatenate base + update, dropping items already present
      - otherwise: the value from `update` wins
    The result must share no mutable objects with the inputs: changing a nested list in
    the result must not change `base` or `update`.
    Hint: copy.deepcopy, isinstance.
    """
    raise NotImplementedError("TODO: exercise 3")
