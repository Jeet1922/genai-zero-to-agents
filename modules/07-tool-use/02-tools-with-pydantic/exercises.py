"""07.02 exercises: reading schemas, writing a validated tool, and choosing tools. Run the checks with:

uv run pytest modules/07-tool-use/02-tools-with-pydantic --target=exercises
"""

import re
from collections.abc import Sequence
from contextlib import closing  # noqa: F401  (useful for exercise 2)
from typing import Annotated, Any  # noqa: F401  (Annotated is useful for exercise 2)

from pydantic import Field  # noqa: F401  (useful for exercise 2)

from common.store import connect  # noqa: F401  (useful for exercise 2)
from common.tools import Tool, ToolError, tool  # noqa: F401

ORDER_ID_PATTERN = r"^HP-\d{6}$"
RETURN_WINDOW_DAYS = 60  # returns-policy.md: unused items, 60 days from delivery
PRO_RETURN_WINDOW_DAYS = 90  # Pro tier members get 90 days
RETURN_FEE_CENTS = 750  # $7.50 prepaid-label fee, waived for Plus and Pro members


# Exercise 1 (easy)
def schema_summary(t: Tool) -> list[str]:
    """One line per parameter of t.spec.parameters, in the order of "properties":

        "<name>: <type> (required)"   if the name is in the schema's "required" list
        "<name>: <type> (optional)"   otherwise

    <type> is the property's "type" (e.g. "string", "integer", "array"). If the property has
    no "type" but has "anyOf" (what `str | None` produces), join the "type" of each option
    with " | " (e.g. "string | null"). If neither is present, use "any".
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
# TODO: give both parameters Annotated constraints so the generated schema and the validation
# enforce them: order_id must match ORDER_ID_PATTERN, days_since_delivery must be 0..365. Add
# a description to each with Field(description=...). Keep the names and the decorator.
@tool
def refund_estimate(order_id: str, days_since_delivery: int) -> dict[str, Any]:
    """Estimate the refund for returning a whole delivered order, following the returns policy.

    Rules (data from the sample database via `connect()`; join orders to customers for the tier):
      - unknown order id                 -> raise ToolError mentioning the order id
      - order status is not "delivered"  -> raise ToolError mentioning the status
      - window_days is PRO_RETURN_WINDOW_DAYS for "pro" customers, RETURN_WINDOW_DAYS otherwise
      - eligible is days_since_delivery <= window_days
      - fee_cents is 0 for "plus" and "pro" customers, RETURN_FEE_CENTS for "standard"
      - refund_cents is total_cents - fee_cents when eligible, else 0 (and fee_cents is then 0)
    Return {"order_id", "tier", "eligible", "window_days", "fee_cents", "refund_cents"}.
    """
    raise NotImplementedError("TODO: exercise 2")


_STOPWORD_LIST = """
    a an and any are as at be by can do does for from get i in is it its me my of on one or
    our please the this to use what when where which with you your
    """
STOPWORDS = frozenset(_STOPWORD_LIST.split())


def words(text: str) -> set[str]:
    """Given (not a TODO): lowercase [a-z0-9] runs minus STOPWORDS; a trailing "s" is removed
    from words longer than 3 letters, so "orders" and "order" match. Underscores split words,
    so "check_stock" -> {"check", "stock"}."""
    found = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        found.add(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return found


# Exercise 3 (hard)
def select_tools(tools: Sequence[Tool], question: str, max_tools: int) -> list[Tool]:
    """Pick at most `max_tools` tools to send with this question, to keep the prompt small.

    Score each tool by the number of distinct words it shares with the question:
    len(words(question) & words(tool.name + " " + tool.description)).
    Drop tools that score 0. Sort by score, highest first; break ties by tool name (A-Z).
    Return the first max_tools (none if max_tools <= 0).
    """
    raise NotImplementedError("TODO: exercise 3")
