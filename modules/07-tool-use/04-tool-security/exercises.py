"""07.04 exercises: constrain model-generated arguments in your own code. Check your work:

uv run pytest modules/07-tool-use/04-tool-security --target=exercises
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Columns a report may filter on (exercise 2).
ALLOWED_ORDER_FILTERS = {"status", "carrier", "customer_id"}


# Exercise 1 (easy)
def safe_join(base_dir: Path, user_path: str) -> Path:
    """Join user_path onto base_dir and return the resolved path, or raise ValueError if it
    would escape base_dir.

    - Resolve both sides with Path.resolve() so "..", symlinks and absolute paths are
      collapsed to a real location before you compare.
    - The result is allowed only if it is base_dir itself or somewhere beneath it.
      safe_join(Path("/data/docs"), "a.md")        -> /data/docs/a.md
      safe_join(Path("/data/docs"), "../secret")   -> ValueError
      safe_join(Path("/data/docs"), "/etc/passwd") -> ValueError
    Hint: `base in target.parents` tells you whether target is inside base.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def build_order_query(filters: dict[str, str]) -> tuple[str, list[str]]:
    """Build a safe SELECT over the orders table from a dict of {column: value} filters.

    Return (sql, params) where:
      - every column is checked against ALLOWED_ORDER_FILTERS; an unknown column raises
        ValueError (a column name can never be a bound parameter, so it must be validated)
      - every value becomes a "?" placeholder, and the matching value goes into params IN
        ORDER, so the query is immune to SQL injection
      - the clauses are joined with " AND "; with no filters, select all rows
    Example: {"status": "shipped", "carrier": "UPS"} ->
      ("SELECT order_id, status FROM orders WHERE status = ? AND carrier = ?",
       ["shipped", "UPS"])
    An empty dict -> ("SELECT order_id, status FROM orders", []).
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
@dataclass
class GuardedTool:
    """Wrap a function so a model cannot misuse it. Call it with gt(**arguments).

    Constructor fields:
      func:        the function to protect
      validator:   callable(dict) -> bool; reject arguments it returns False for
      max_calls:   how many times this tool may run in one session
      amount_key:  the name of the money argument to cap (e.g. "amount_cents"), or None
      amount_cap:  a call with arguments[amount_key] >= amount_cap needs approval
      approve:     callable(dict) -> bool asked for approval above the cap (default: deny)

    Calling gt(**arguments) must, in this order:
      1. append {"arguments": arguments, "outcome": <result>} to self.audit for EVERY call
      2. if self.calls >= max_calls: outcome "denied: budget", raise ToolError
      3. if validator(arguments) is False: outcome "denied: invalid", raise ToolError
      4. if amount_key is set and arguments[amount_key] >= amount_cap and approve(arguments)
         is False: outcome "denied: approval", raise ToolError
      5. otherwise run func(**arguments), record outcome "ok", increment self.calls, and
         return the function's result. A denied call does NOT count against max_calls.
    Use common.tools.ToolError for every rejection.
    """

    func: Callable[..., Any]
    validator: Callable[[dict[str, Any]], bool] = lambda _args: True
    max_calls: int = 3
    amount_key: str | None = None
    amount_cap: int = 0
    approve: Callable[[dict[str, Any]], bool] = lambda _args: False
    calls: int = 0
    audit: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, **arguments: Any) -> Any:
        raise NotImplementedError("TODO: exercise 3")
