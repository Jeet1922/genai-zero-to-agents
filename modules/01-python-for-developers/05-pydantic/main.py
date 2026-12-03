"""01.05: Pydantic for validation and structured data.

Validates messy webhook payloads from a helpdesk: type coercion, constraints, custom field and
model validators, nested models, readable error reports, serialization, strict mode, and the
JSON Schema that later lessons hand to an LLM so it returns data in exactly this shape.

Run it with:
    uv run python modules/01-python-for-developers/05-pydantic/main.py
    # or
    make run-lesson LESSON=01-python-for-developers/05-pydantic
"""

import json
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from common import run_main
from common.utils import banner, show, step

Category = Literal["shipping", "returns", "billing", "product_defect", "account", "sizing"]
OrderId = Annotated[str, Field(pattern=r"^HP-\d{6}$", description="Order id like HP-123456")]


class Customer(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # trim every string field

    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$")
    tier: Literal["standard", "plus", "pro"] = "standard"

    @field_validator("email", mode="before")  # runs BEFORE the pattern check
    @classmethod
    def lowercase_email(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value


class TicketEvent(BaseModel):
    """One helpdesk webhook payload."""

    model_config = ConfigDict(extra="forbid")  # unknown fields are an error, not silently kept

    ticket_id: str = Field(pattern=r"^T-\d{5}$")
    created_at: datetime
    category: Category
    subject: str = Field(min_length=3, max_length=120)
    customer: Customer
    order_id: OrderId | None = None
    refund_amount: Decimal | None = Field(default=None, ge=0, max_digits=8, decimal_places=2)
    tags: list[str] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def refund_needs_order(self) -> "TicketEvent":
        """Cross-field rule: a refund must reference an order."""
        if self.refund_amount is not None and self.order_id is None:
            raise ValueError("refund_amount requires order_id")
        return self


class TriageDecision(BaseModel):
    """The shape we will ask an LLM to produce in Module 04."""

    category: Category
    priority: Literal["low", "medium", "high", "urgent"]
    summary: str = Field(max_length=200, description="One sentence for the agent dashboard")
    needs_human: bool = Field(description="True if policy requires a person to respond")


PAYLOADS = [
    # 1. valid; Pydantic coerces strings: timestamp -> datetime, "19.99" -> Decimal
    """{"ticket_id": "T-10042", "created_at": "2026-10-03T14:20:00", "category": "billing",
        "subject": "Charged twice for order HP-207604",
        "customer": {"email": "  Ada@Example.COM ", "tier": "plus"},
        "order_id": "HP-207604", "refund_amount": "19.99", "tags": ["duplicate-charge"]}""",
    # 2. several problems at once
    """{"ticket_id": "10043", "created_at": "yesterday", "category": "complaint",
        "subject": "Hi", "customer": {"email": "not-an-email"}, "priority": "high"}""",
    # 3. each field is fine on its own, but the cross-field rule fails
    """{"ticket_id": "T-10044", "created_at": "2026-10-03T15:00:00", "category": "returns",
        "subject": "Refund for my jacket", "customer": {"email": "lee@example.org"},
        "refund_amount": 120}""",
]


def explain(error: ValidationError) -> list[str]:
    """Flatten Pydantic's structured errors into 'field.path: message' lines."""
    return [f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in error.errors()]


def main() -> None:
    banner("01.05 Pydantic")

    step(1, "Validate and coerce a good payload")
    event = TicketEvent.model_validate_json(PAYLOADS[0])
    show("created_at type", type(event.created_at).__name__)
    show("refund_amount", repr(event.refund_amount))
    show("customer.email (stripped, lowered)", event.customer.email)
    show("model_dump(include=...)", event.model_dump(include={"ticket_id", "category"}))

    step(2, "A bad payload: every problem is reported at once")
    try:
        TicketEvent.model_validate_json(PAYLOADS[1])
    except ValidationError as err:
        show("error count", err.error_count())
        for line in explain(err):
            print(f"    - {line}")

    step(3, "Cross-field validation with a model validator")
    try:
        TicketEvent.model_validate_json(PAYLOADS[2])
    except ValidationError as err:
        for line in explain(err):
            print(f"    - {line}")

    step(4, "Lax (default) vs. strict mode")
    adapter = TypeAdapter(int)
    show("lax int from '42'", adapter.validate_python("42"))
    try:
        adapter.validate_python("42", strict=True)
    except ValidationError as err:
        show("strict int from '42'", explain(err)[0])

    step(5, "Validate a whole batch with TypeAdapter")
    batch = TypeAdapter(list[Customer]).validate_python(
        [{"email": "kim@example.com"}, {"email": "ola@example.net", "tier": "pro"}]
    )
    show("customers", [f"{c.email} ({c.tier})" for c in batch])

    step(6, "Serialize back to JSON")
    show("model_dump_json(exclude_none)", event.model_dump_json(exclude_none=True)[:90] + "...")

    step(7, "JSON Schema: the contract we will give an LLM")
    schema = TriageDecision.model_json_schema()
    show("schema size", f"{len(json.dumps(schema))} characters of JSON")
    show("required", schema["required"])
    for name, prop in schema["properties"].items():
        rule = prop.get("enum") or {k: v for k, v in prop.items() if k in ("type", "maxLength")}
        show(f"  {name}", rule)
    reply = (
        '{"category": "billing", "priority": "high",'
        ' "summary": "Duplicate charge.", "needs_human": true}'
    )
    show("validated LLM-style reply", TriageDecision.model_validate_json(reply))


if __name__ == "__main__":
    run_main(main)
