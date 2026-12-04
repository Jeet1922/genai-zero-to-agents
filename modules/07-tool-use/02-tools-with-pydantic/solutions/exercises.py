"""Reference solutions for 07.02."""

import re
from collections.abc import Sequence
from contextlib import closing
from typing import Annotated, Any

from pydantic import Field

from common.store import connect
from common.tools import Tool, ToolError, tool

ORDER_ID_PATTERN = r"^HP-\d{6}$"
RETURN_WINDOW_DAYS = 60
PRO_RETURN_WINDOW_DAYS = 90
RETURN_FEE_CENTS = 750


def schema_summary(t: Tool) -> list[str]:
    schema = t.spec.parameters
    required = set(schema.get("required", []))
    lines = []
    for name, prop in schema.get("properties", {}).items():
        if "type" in prop:
            kind = str(prop["type"])
        elif "anyOf" in prop:
            kind = " | ".join(str(option.get("type", "any")) for option in prop["anyOf"])
        else:
            kind = "any"
        lines.append(f"{name}: {kind} ({'required' if name in required else 'optional'})")
    return lines


@tool
def refund_estimate(
    order_id: Annotated[
        str, Field(pattern=ORDER_ID_PATTERN, description="Order id, e.g. HP-207604.")
    ],
    days_since_delivery: Annotated[
        int, Field(ge=0, le=365, description="Days since the order was delivered (0-365).")
    ],
) -> dict[str, Any]:
    """Estimate the refund for returning a whole delivered order, following the returns policy."""
    with closing(connect()) as db:
        row = db.execute(
            "SELECT o.status, o.total_cents, c.tier FROM orders o "
            "JOIN customers c ON c.customer_id = o.customer_id WHERE o.order_id = ?",
            (order_id,),
        ).fetchone()
    if row is None:
        raise ToolError(f"no order with id {order_id}")
    if row["status"] != "delivered":
        raise ToolError(f"order {order_id} is {row['status']}; only delivered orders qualify")
    window = PRO_RETURN_WINDOW_DAYS if row["tier"] == "pro" else RETURN_WINDOW_DAYS
    eligible = days_since_delivery <= window
    fee = RETURN_FEE_CENTS if eligible and row["tier"] == "standard" else 0
    return {
        "order_id": order_id,
        "tier": row["tier"],
        "eligible": eligible,
        "window_days": window,
        "fee_cents": fee,
        "refund_cents": row["total_cents"] - fee if eligible else 0,
    }


_STOPWORD_LIST = """
    a an and any are as at be by can do does for from get i in is it its me my of on one or
    our please the this to use what when where which with you your
    """
STOPWORDS = frozenset(_STOPWORD_LIST.split())


def words(text: str) -> set[str]:
    found = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        found.add(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return found


def select_tools(tools: Sequence[Tool], question: str, max_tools: int) -> list[Tool]:
    if max_tools <= 0:
        return []
    wanted = words(question)
    scored = [(len(wanted & words(f"{t.name} {t.description}")), t) for t in tools]
    ranked = sorted((pair for pair in scored if pair[0] > 0), key=lambda p: (-p[0], p[1].name))
    return [t for _, t in ranked[:max_tools]]
