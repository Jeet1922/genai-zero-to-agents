import json
from typing import Annotated

from pydantic import Field

from common.llm import ToolCall
from common.tools import ToolError, execute, tool


@tool
def get_order_status(order_id: str, include_items: bool = False) -> dict[str, object]:
    """Look up the shipping status of one order.

    Extra detail the model does not need.
    """
    if order_id == "HP-000000":
        raise ToolError("order not found")
    return {"order_id": order_id, "status": "shipped", "items": include_items}


def test_spec_from_signature() -> None:
    spec = get_order_status.spec
    assert spec.name == "get_order_status"
    assert spec.description == "Look up the shipping status of one order."
    assert spec.parameters["required"] == ["order_id"]
    assert spec.parameters["properties"]["include_items"]["type"] == "boolean"


@tool
def check_stock(
    sku: Annotated[str, Field(pattern=r"^HP-[A-Z0-9-]+$", description="Product SKU.")],
    quantity: Annotated[int, Field(ge=1, le=50)] = 1,
) -> str:
    """Check stock."""
    return f"{quantity} x {sku}: in stock"


def test_annotated_constraints_reach_schema_and_validation() -> None:
    props = check_stock.spec.parameters["properties"]
    assert props["sku"]["pattern"] == r"^HP-[A-Z0-9-]+$"
    assert props["sku"]["description"] == "Product SKU."
    assert (props["quantity"]["minimum"], props["quantity"]["maximum"]) == (1, 50)
    bad = execute([check_stock], ToolCall(id="1", name="check_stock", arguments={"sku": "tent"}))
    assert "invalid arguments" in bad.content and "sku" in bad.content
    too_many = execute(
        [check_stock],
        ToolCall(id="2", name="check_stock", arguments={"sku": "HP-X", "quantity": 99}),
    )
    assert "quantity" in too_many.content


def test_execute_success_validation_error_tool_error_and_unknown() -> None:
    ok = execute(
        [get_order_status],
        ToolCall(id="1", name="get_order_status", arguments={"order_id": "HP-1"}),
    )
    assert json.loads(ok.content)["status"] == "shipped" and ok.tool_call_id == "1"
    bad = execute([get_order_status], ToolCall(id="2", name="get_order_status", arguments={}))
    assert "invalid arguments" in bad.content and "order_id" in bad.content
    missing = execute(
        [get_order_status],
        ToolCall(id="3", name="get_order_status", arguments={"order_id": "HP-000000"}),
    )
    assert json.loads(missing.content) == {"error": "order not found"}
    unknown = execute([get_order_status], ToolCall(id="4", name="cancel_order", arguments={}))
    assert "unknown tool" in unknown.content
