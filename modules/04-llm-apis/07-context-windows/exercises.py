"""04.07 exercises: keeping conversations inside a token budget. Run the checks with:

uv run pytest modules/04-llm-apis/07-context-windows --target=exercises
"""

from collections.abc import Callable

from common.llm import Message


# Exercise 1 (easy)
def estimate_tokens(
    messages: list[Message], chars_per_token: float = 4.0, overhead: int = 4
) -> int:
    """Sum over messages of ceil(len(content) / chars_per_token) + overhead."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def fit_to_budget(
    messages: list[Message], budget: int, count: Callable[[list[Message]], int]
) -> list[Message]:
    """Drop the OLDEST non-system messages until count(result) <= budget. Always keep every
    system message and the final message (the current question), even if that alone exceeds
    the budget. Preserve order.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def compact(
    messages: list[Message],
    keep_recent: int,
    summarize: Callable[[list[Message]], str],
    pinned: list[str],
) -> list[Message]:
    """Replace everything except system messages and the last `keep_recent` non-system messages
    with ONE system message: "Earlier conversation: <summary>" followed by one line
    "Pinned: <fact>" per pinned fact that appears in the replaced messages' text but NOT in the
    summary (summaries drop details; pinning order IDs, names, and amounts is common practice).
    Order: original system messages, the new summary message, then the recent messages.
    If there is nothing to replace, return the messages unchanged (and don't call summarize).
    """
    raise NotImplementedError("TODO: exercise 3")
