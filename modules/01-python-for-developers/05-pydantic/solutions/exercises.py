"""Reference solutions for 01.05."""

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class ShippingAddress(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    postal_code: str = Field(pattern=r"^\d{5}(-\d{4})?$")
    country: str = Field(default="US", pattern=r"^[A-Z]{2}$")

    @field_validator("country", mode="before")
    @classmethod
    def uppercase_country(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value


class RefundRequest(BaseModel):
    order_total: Decimal = Field(gt=0)
    refund: Decimal = Field(ge=0)
    reason: str = Field(min_length=5)

    @model_validator(mode="after")
    def refund_within_total(self) -> "RefundRequest":
        if self.refund > self.order_total:
            raise ValueError("refund exceeds order total")
        return self


def parse_jsonl(text: str, model: type[BaseModel]) -> tuple[list[BaseModel], list[str]]:
    valid: list[BaseModel] = []
    errors: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            valid.append(model.model_validate_json(line))
        except ValidationError as err:
            for detail in err.errors():
                location = ".".join(str(part) for part in detail["loc"]) or "<json>"
                errors.append(f"line {number}: {location}: {detail['msg']}")
    return valid, errors
