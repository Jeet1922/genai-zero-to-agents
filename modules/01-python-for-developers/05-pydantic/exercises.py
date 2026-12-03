"""01.05 exercises: Pydantic models and validators. Run the checks with:

uv run pytest modules/01-python-for-developers/05-pydantic --target=exercises
"""

from decimal import Decimal  # noqa: F401  (you will need it)

from pydantic import BaseModel


# Exercise 1 (easy)
class ShippingAddress(BaseModel):
    """Add fields and constraints so that:
    - name: str, 1-80 characters, surrounding whitespace stripped
    - postal_code: str matching 5 digits, optionally "-" and 4 more (e.g. "97201" or "97201-1234")
    - country: exactly 2 uppercase letters, default "US"; lowercase input like "us" is uppercased
    Hint: ConfigDict(str_strip_whitespace=True), Field(pattern=..., min_length=...),
    and a @field_validator("country", mode="before") to uppercase before the pattern check.
    """

    # TODO: exercise 1 — replace this comment with the three fields and the validator


# Exercise 2 (medium)
class RefundRequest(BaseModel):
    """Fields: order_total: Decimal (> 0), refund: Decimal (>= 0), reason: str (min 5 chars).
    Add a model validator (mode="after") that raises ValueError("refund exceeds order total")
    when refund > order_total.
    """

    # TODO: exercise 2


# Exercise 3 (hard)
def parse_jsonl(text: str, model: type[BaseModel]) -> tuple[list[BaseModel], list[str]]:
    """Validate one JSON object per line. Return (valid_models, errors).

    Skip blank lines. Each error string looks like:
        "line 3: customer.email: String should match pattern '...'"
    i.e. f"line {n}: {dotted location}: {message}", one string per individual error,
    with n counting from 1 over ALL lines (including blank ones).
    Invalid JSON produces errors too (Pydantic reports them; location may be empty,
    in which case use "<json>").
    Hint: model.model_validate_json, ValidationError.errors().
    """
    raise NotImplementedError("TODO: exercise 3")
