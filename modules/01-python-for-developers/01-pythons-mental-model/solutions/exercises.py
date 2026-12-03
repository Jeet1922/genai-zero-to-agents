"""Reference solutions for 01.01."""

import copy
from typing import Any


def describe(value: object) -> str:
    return f"{type(value).__name__} ({'truthy' if value else 'falsy'})"


def add_note(note: str, notes: list[str] | None = None) -> list[str]:
    if notes is None:
        notes = []
    cleaned = note.strip()
    if cleaned:
        notes.append(cleaned)
    return notes


def merge_tickets(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = copy.deepcopy(base)
    for key, new in update.items():
        old = merged.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            merged[key] = merge_tickets(old, new)
        elif isinstance(old, list) and isinstance(new, list):
            merged[key] = old + [copy.deepcopy(item) for item in new if item not in old]
        else:
            merged[key] = copy.deepcopy(new)
    return merged
