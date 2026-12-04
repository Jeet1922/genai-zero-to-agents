"""07.04 reference solutions."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.tools import ToolError

ALLOWED_ORDER_FILTERS = {"status", "carrier", "customer_id"}


# Exercise 1 (easy)
def safe_join(base_dir: Path, user_path: str) -> Path:
    base = base_dir.resolve()
    target = (base / user_path).resolve()
    if base != target and base not in target.parents:
        raise ValueError(f"path escapes the allowed folder: {user_path!r}")
    return target


# Exercise 2 (medium)
def build_order_query(filters: dict[str, str]) -> tuple[str, list[str]]:
    clauses: list[str] = []
    params: list[str] = []
    for column, value in filters.items():
        if column not in ALLOWED_ORDER_FILTERS:
            raise ValueError(f"'{column}' is not a filterable column")
        clauses.append(f"{column} = ?")
        params.append(str(value))
    sql = "SELECT order_id, status FROM orders"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    return sql, params


# Exercise 3 (hard)
@dataclass
class GuardedTool:
    func: Callable[..., Any]
    validator: Callable[[dict[str, Any]], bool] = lambda _args: True
    max_calls: int = 3
    amount_key: str | None = None
    amount_cap: int = 0
    approve: Callable[[dict[str, Any]], bool] = lambda _args: False
    calls: int = 0
    audit: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, **arguments: Any) -> Any:
        entry: dict[str, Any] = {"arguments": arguments, "outcome": ""}
        self.audit.append(entry)
        if self.calls >= self.max_calls:
            entry["outcome"] = "denied: budget"
            raise ToolError("session call budget spent")
        if not self.validator(arguments):
            entry["outcome"] = "denied: invalid"
            raise ToolError("arguments failed validation")
        if (
            self.amount_key is not None
            and arguments.get(self.amount_key, 0) >= self.amount_cap
            and not self.approve(arguments)
        ):
            entry["outcome"] = "denied: approval"
            raise ToolError("a human must approve this call")
        result = self.func(**arguments)
        entry["outcome"] = "ok"
        self.calls += 1
        return result
