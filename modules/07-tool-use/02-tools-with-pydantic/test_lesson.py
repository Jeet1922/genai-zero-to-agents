import json
import re
from contextlib import closing
from typing import Any

import pytest

from common.llm import ChatResponse, FakeLLM, Message, ToolCall
from common.store import connect
from common.tools import ToolError, execute, tool


class FakeSupportModel:
    """Offline stand-in that reads the tool specs it was sent (FakeLLM records them).

    Step 3: with vague descriptions it always picks get_order_status; with precise ones it
    picks the expected tool. Step 4: one wrong limit that it then fixes, one parallel call,
    one return request, and one question it never stops looking up (hits max rounds).
    """

    def __init__(self, main: Any) -> None:
        self.expected = dict(main.SELECTION_QUESTIONS)
        self.loop = main.LOOP_QUESTIONS
        self.llm = FakeLLM(responder=self.respond)

    def respond(self, messages: list[Message]) -> ChatResponse | str:
        tools = self.llm.calls[-1]["tools"]
        question, last = messages[1].content, messages[-1]
        if question in self.expected:
            vague = any(len(t.description) < 20 for t in tools)
            return FakeLLM.tool_call("get_order_status" if vague else self.expected[question])
        if question == self.loop[0]:
            if last.role == "user":
                return FakeLLM.tool_call(
                    "list_customer_orders", customer_id="C-1029", status="pending", limit=50
                )
            if "invalid arguments" in last.content:
                return FakeLLM.tool_call(
                    "list_customer_orders", "call_2", customer_id="C-1029", status="pending"
                )
            return f"You have {len(json.loads(last.content)['orders'])} pending orders."
        if question == self.loop[1]:
            if last.role == "user":
                return ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="a",
                            name="check_stock",
                            arguments={"sku": "HP-STOVE-EMB", "quantity": 2},
                        ),
                        ToolCall(id="b", name="get_product", arguments={"sku": "HP-STOVE-EMB"}),
                    ]
                )
            return "Yes, we have 3 in stock at $64.00 each."
        if question == self.loop[2]:
            if last.role == "user":
                return FakeLLM.tool_call(
                    "create_return_request",
                    order_id="HP-207604",
                    reason="wrong_size",
                    items=["HP-SHELL-HRB"],
                )
            return f"Your return {json.loads(last.content)['return_id']} has been started."
        return FakeLLM.tool_call("get_order_status", order_id="HP-597872")  # never answers


def test_main_runs_offline(lesson, capsys):
    main = lesson("main.py")
    model = FakeSupportModel(main)
    main.main(provider=model.llm)
    out = capsys.readouterr().out
    for n in range(1, 5):
        assert f"[Step {n}]" in out
    assert '"pattern": "^C-\\\\d{4}$"' in out  # the schema printed in Step 1
    assert "only delivered orders can be returned" in out
    assert "get_order_status x4" in out
    assert re.search(r"vague: correct tool\s+1/6", out)
    assert re.search(r"precise: correct tool\s+6/6", out)
    assert "Your return RA-10001 has been started." in out
    assert "stopped after 4 rounds" in out
    assert re.search(r"return requests created\s+1\n", out)
    assert re.search(r"(\d+) before, \1 after", out)
    assert len(model.llm.calls) == 12 + 3 + 2 + 2 + 4
    assert all(len(c["tools"]) == 5 for c in model.llm.calls)


def test_generated_schemas(lesson):
    m = lesson("main.py")
    order = m.get_order_status.spec.parameters
    assert order["required"] == ["order_id"]
    assert order["properties"]["order_id"]["pattern"] == m.ORDER_ID_PATTERN
    assert "HP-207604" in order["properties"]["order_id"]["description"]
    listing = m.list_customer_orders.spec.parameters
    assert listing["required"] == ["customer_id"]
    assert (
        listing["properties"]["limit"]["minimum"],
        listing["properties"]["limit"]["maximum"],
    ) == (1, 20)
    assert listing["properties"]["limit"]["default"] == 5
    assert "any" in listing["properties"]["status"]["enum"]
    assert "Implementation note" not in m.get_order_status.description
    returns = m.make_return_tool([]).spec.parameters
    assert returns["properties"]["items"]["type"] == "array"
    assert returns["properties"]["items"]["minItems"] == 1


def test_bad_calls_become_error_messages(lesson):
    m = lesson("main.py")
    tools = m.build_tools([])
    contents = {call.id: execute(tools, call).content for _, call in m.BAD_CALLS}
    for call_id in ("c1", "c2", "c3", "c4", "c5"):
        assert json.loads(contents[call_id])["error"] == "invalid arguments", call_id
    assert "limit" in contents["c2"] and "status" in contents["c3"] and "items" in contents["c5"]
    assert "no order" in contents["c6"]
    assert "only delivered" in contents["c7"]
    stock = json.loads(contents["c8"])
    assert stock["requested"] == 4 and stock["can_fill"] is False  # 3 stoves in stock


def test_return_tool_writes_only_to_its_list(lesson):
    m = lesson("main.py")
    desk: list[dict[str, Any]] = []
    tools = m.build_tools(desk)
    args = {"order_id": "HP-207604", "reason": "wrong_size", "items": ["HP-SHELL-HRB"]}
    ok = json.loads(
        execute(tools, ToolCall(id="1", name="create_return_request", arguments=args)).content
    )
    assert ok["return_id"] == "RA-10001" and desk == [ok]
    again = execute(tools, ToolCall(id="2", name="create_return_request", arguments=args)).content
    assert "already exists" in again
    wrong = {**args, "items": ["HP-TENT-2P"]}
    assert (
        "not in order"
        in execute(tools, ToolCall(id="3", name="create_return_request", arguments=wrong)).content
    )
    assert len(desk) == 1


def test_list_customer_orders_filters_and_limits(lesson):
    m = lesson("main.py")
    result = m.list_customer_orders(customer_id="C-1016", status="any", limit=2)
    assert len(result["orders"]) == 2
    assert result["orders"][0]["ordered_on"] >= result["orders"][1]["ordered_on"]
    delivered = m.list_customer_orders(customer_id="C-1016", status="delivered", limit=20)
    assert delivered["orders"] and {o["status"] for o in delivered["orders"]} == {"delivered"}
    with pytest.raises(ToolError):
        m.list_customer_orders(customer_id="C-9999", status="any", limit=5)


def test_exercise_1_schema_summary(exercises):
    @tool
    def sample(
        order_id: str, items: list[str], limit: int = 5, note: str | None = None, extra: Any = None
    ) -> str:
        """A sample tool."""
        return ""

    assert exercises.schema_summary(sample) == [
        "order_id: string (required)",
        "items: array (required)",
        "limit: integer (optional)",
        "note: string | null (optional)",
        "extra: any (optional)",
    ]


def _order(status: str, tier: str) -> tuple[str, int]:
    with closing(connect()) as db:
        row = db.execute(
            "SELECT o.order_id, o.total_cents FROM orders o JOIN customers c USING (customer_id) "
            "WHERE o.status = ? AND c.tier = ? ORDER BY o.order_id LIMIT 1",
            (status, tier),
        ).fetchone()
    assert row is not None, (status, tier)
    return row["order_id"], row["total_cents"]


def test_exercise_2_refund_estimate(exercises):
    t = exercises.refund_estimate
    props = t.spec.parameters["properties"]
    assert props["order_id"]["pattern"] == r"^HP-\d{6}$" and props["order_id"].get("description")
    assert (props["days_since_delivery"]["minimum"], props["days_since_delivery"]["maximum"]) == (
        0,
        365,
    )
    assert props["days_since_delivery"].get("description")

    def run(**args: object) -> dict[str, Any]:
        return json.loads(
            execute([t], ToolCall(id="1", name="refund_estimate", arguments=args)).content
        )

    assert run(order_id="207604", days_since_delivery=3)["error"] == "invalid arguments"
    assert run(order_id="HP-207604", days_since_delivery=400)["error"] == "invalid arguments"
    assert "HP-000000" in run(order_id="HP-000000", days_since_delivery=3)["error"]
    pending, _ = _order("pending", "standard")
    assert "pending" in run(order_id=pending, days_since_delivery=3)["error"]

    standard, total = _order("delivered", "standard")
    assert run(order_id=standard, days_since_delivery=10) == {
        "order_id": standard,
        "tier": "standard",
        "eligible": True,
        "window_days": 60,
        "fee_cents": 750,
        "refund_cents": total - 750,
    }
    late = run(order_id=standard, days_since_delivery=61)
    assert (late["eligible"], late["fee_cents"], late["refund_cents"]) == (False, 0, 0)
    plus, plus_total = _order("delivered", "plus")
    assert run(order_id=plus, days_since_delivery=60)["refund_cents"] == plus_total
    pro, pro_total = _order("delivered", "pro")
    pro_result = run(order_id=pro, days_since_delivery=75)
    assert (pro_result["window_days"], pro_result["eligible"]) == (90, True)
    assert pro_result["refund_cents"] == pro_total


def test_exercise_3_select_tools(exercises):
    @tool
    def get_order_status(order_id: str) -> str:
        """Look up one order: status, carrier, and tracking number."""
        return ""

    @tool
    def check_stock(sku: str) -> str:
        """Check whether a product is in stock."""
        return ""

    @tool
    def get_product(sku: str) -> str:
        """Get a product's price and category."""
        return ""

    @tool
    def list_stores() -> str:
        """List store locations and opening hours."""
        return ""

    tools = [get_order_status, check_stock, get_product, list_stores]

    def names(question: str, k: int) -> list[str]:
        return [t.name for t in exercises.select_tools(tools, question, k)]

    assert names("Is the tent in stock, and what is its price?", 3) == [
        "check_stock",
        "get_product",
    ]
    assert names("Is the tent in stock, and what is its price?", 1) == ["check_stock"]
    assert names("Where is order HP-123456 and its tracking status?", 2) == ["get_order_status"]
    assert names("Which store locations have the tent in stock?", 4) == [
        "list_stores",
        "check_stock",
    ]
    assert names("Hello there!", 4) == []
    assert names("Is the tent in stock?", 0) == []
