"""Reference solutions for 04.07."""

import math
from collections.abc import Callable

from common.llm import Message


def estimate_tokens(
    messages: list[Message], chars_per_token: float = 4.0, overhead: int = 4
) -> int:
    return sum(math.ceil(len(m.content) / chars_per_token) + overhead for m in messages)


def fit_to_budget(
    messages: list[Message], budget: int, count: Callable[[list[Message]], int]
) -> list[Message]:
    if not messages:
        return []
    keep = list(range(len(messages)))
    droppable = [i for i in keep[:-1] if messages[i].role != "system"]
    while droppable and count([messages[i] for i in keep]) > budget:
        keep.remove(droppable.pop(0))
    return [messages[i] for i in keep]


def compact(
    messages: list[Message],
    keep_recent: int,
    summarize: Callable[[list[Message]], str],
    pinned: list[str],
) -> list[Message]:
    systems = [m for m in messages if m.role == "system"]
    others = [m for m in messages if m.role != "system"]
    old, recent = (
        (others[:-keep_recent], others[-keep_recent:]) if keep_recent > 0 else (others, [])
    )
    if not old:
        return messages
    summary = summarize(old)
    old_text = " ".join(m.content for m in old)
    lines = [f"Earlier conversation: {summary}"]
    lines += [f"Pinned: {fact}" for fact in pinned if fact in old_text and fact not in summary]
    return [*systems, Message.system("\n".join(lines)), *recent]
