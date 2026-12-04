import asyncio
import json
import re
import sqlite3
import time
from collections.abc import Iterator
from types import ModuleType

import pytest

from common.llm import ChatResponse, FakeLLM, Message, ToolCall
from common.tools import ToolError, tool

SCHEMA = """
CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT, category TEXT, price_cents INTEGER, stock INTEGER);
CREATE TABLE customers (customer_id TEXT PRIMARY KEY, name TEXT, email TEXT, tier TEXT, city TEXT);
CREATE TABLE orders (order_id TEXT PRIMARY KEY, customer_id TEXT, created_at TEXT, status TEXT,
                     carrier TEXT, tracking TEXT, total_cents INTEGER);
CREATE TABLE order_items (order_id TEXT, sku TEXT, qty INTEGER, unit_price_cents INTEGER);
"""


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    """A tiny shop database with the same schema as data/inventory.sqlite."""
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    db.executemany(
        "INSERT INTO products VALUES (?, ?, ?, ?, ?)",
        [
            ("TN-2P", "Ridgeline 2P Tent", "tents", 34900, 12),
            ("ST-EM", "Ember Camp Stove", "stoves", 8900, 40),
        ],
    )
    db.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?, ?)",
        [
            ("C-1001", "Maya Lopez", "maya@example.com", "pro", "Denver"),
            ("C-1002", "Sam Okafor", "sam@example.com", "basic", "Austin"),
        ],
    )
    db.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("HP-100231", "C-1001", "2026-03-02", "shipped", "UPS", "1Z999AA10123456784", 34900),
            ("HP-100245", "C-1002", "2026-03-04", "processing", "FedEx", "7712 3456 7890", 8900),
            (
                "HP-100250",
                "C-1001",
                "2026-03-05",
                "delivered",
                "USPS",
                "9400 1000 0000 0000",
                17800,
            ),
        ],
    )
    db.executemany(
        "INSERT INTO order_items VALUES (?, ?, ?, ?)",
        [
            ("HP-100231", "TN-2P", 1, 34900),
            ("HP-100245", "ST-EM", 1, 8900),
            ("HP-100250", "ST-EM", 2, 8900),
        ],
    )
    yield db
    db.close()


@pytest.fixture
def fast(lesson: object) -> object:
    return lesson("main.py").Timing(latency_s=0.05, timeout_s=0.2, carrier_delay_s=0.4)  # type: ignore[operator]


def answering_model(messages: list[Message]) -> ChatResponse | str:
    """Stand-in for the real model: batches 3 lookups, fixes the malformed id, then answers."""
    tool_msgs = [m for m in messages if m.role == "tool"]
    if not tool_msgs:
        ids = re.findall(r"HP-\d+|\b\d{6}\b", messages[-1].content)
        return ChatResponse(
            tool_calls=[
                ToolCall(id=f"c{n}", name="get_order_status", arguments={"order_id": oid})
                for n, oid in enumerate(ids)
            ]
        )
    errors = [m.content for m in tool_msgs if "not a valid order id" in m.content]
    if errors and not any(m.tool_call_id == "fix" for m in tool_msgs):
        digits = re.search(r"'(\d+)' is not", errors[0])
        assert digits, errors[0]
        return FakeLLM.tool_call("get_order_status", "fix", order_id=f"HP-{digits.group(1)}")
    return "All three orders found."


def test_main_runs_offline(lesson, capsys, conn, fast):
    llm = FakeLLM(responder=answering_model)
    lesson("main.py").main(provider=llm, conn=conn, timing=fast)
    out = capsys.readouterr().out
    assert "one result per call" in out and "NO:" not in out
    assert '"error": "timeout"' in out and '"retryable": true' in out
    assert "invalid arguments" in out and "unknown tool 'cancel_order'" in out
    assert re.search(r"recovered the malformed id\s+yes", out)
    assert re.search(r"most calls in one response\s+3", out)
    assert re.search(r"stopped because\s+repeated_call", out)
    assert out.count("stopped because") == 3
    assert len(llm.calls) == 3  # batch, retry, answer
    assert all(call["tools"] for call in llm.calls)


def test_parallel_is_faster_and_ids_match(lesson, conn, fast):
    m = lesson("main.py")
    backend = m.OrderBackend.load(conn, fast)
    tools = m.make_tools(backend)
    calls = [
        ToolCall(id=f"id-{oid}", name="get_order_status", arguments={"order_id": oid})
        for oid in backend.orders
    ]
    start = time.perf_counter()
    results = asyncio.run(m.run_parallel(tools, calls, 1.0))
    assert time.perf_counter() - start < 3 * fast.latency_s
    for msg in results:
        assert msg.role == "tool"
        assert json.loads(msg.content)["order_id"] == msg.tool_call_id.removeprefix("id-")


def test_timeout_and_error_messages(lesson, conn, fast):
    m = lesson("main.py")
    tools = m.make_tools(m.OrderBackend.load(conn, fast))
    calls = [
        ToolCall(id="t", name="track_shipment", arguments={"tracking_number": "7712 3456 7890"}),
        ToolCall(id="bad", name="get_order_status", arguments={"order_id": "100231"}),
        ToolCall(id="missing", name="get_order_status", arguments={"order_id": "HP-999999"}),
    ]
    results = {
        msg.tool_call_id: json.loads(msg.content)
        for msg in asyncio.run(m.run_parallel(tools, calls, fast.timeout_s))
    }
    assert results["t"]["error"] == "timeout" and results["t"]["retryable"] is True
    assert "HP-" in results["bad"]["error"]
    assert "No order" in results["missing"]["error"]
    assert m.malformed("HP-100231") == "100231"
    assert m.id_shape("hp-100231") == "HP-999999"


def test_loop_handles_one_call_per_round_and_max_rounds(lesson, conn, fast):
    m = lesson("main.py")
    tools = m.make_tools(m.OrderBackend.load(conn, fast))
    one_by_one = FakeLLM(
        [
            FakeLLM.tool_call("get_order_status", "1", order_id="HP-100231"),
            FakeLLM.tool_call("get_order_status", "2", order_id="HP-100245"),
            FakeLLM.tool_call("get_order_status", "3", order_id="HP-100250"),
            "Shipped, processing, delivered.",
        ]
    )
    result = m.tool_loop(one_by_one, tools, [Message.user("status?")], timeout_s=1.0)
    assert (result.rounds, result.stopped_reason) == (4, "answered")
    assert [msg.role for msg in result.messages[1:]] == ["assistant", "tool"] * 3
    endless = FakeLLM(
        [FakeLLM.tool_call("get_order_status", str(n), order_id=f"HP-10{n:04d}") for n in range(9)]
    )
    capped = m.tool_loop(endless, tools, [Message.user("status?")], max_rounds=2, timeout_s=1.0)
    assert (capped.rounds, capped.stopped_reason) == (2, "max_rounds")


# --- exercises --------------------------------------------------------------------------------
@tool
def lookup_order(order_id: str) -> dict[str, str]:
    """Look up one order."""
    time.sleep(0.2)
    if not order_id.startswith("HP-"):
        raise ToolError("order ids look like HP-100231")
    return {"order_id": order_id, "status": "shipped"}


@tool
def slow_carrier(tracking_number: str) -> str:
    """Ask the carrier."""
    time.sleep(0.6)
    return "in transit"


def test_error_payload(exercises: ModuleType):
    text = exercises.error_payload("timeout", "carrier did not answer", True)
    assert json.loads(text) == {
        "error": "timeout",
        "message": "carrier did not answer",
        "retryable": True,
    }
    assert '"retryable": false' in exercises.error_payload("not_found", "no such order", False)


def test_run_calls(exercises: ModuleType):
    calls = [
        ToolCall(id="slow", name="slow_carrier", arguments={"tracking_number": "1Z"}),
        ToolCall(id="a", name="lookup_order", arguments={"order_id": "HP-1"}),
        ToolCall(id="b", name="lookup_order", arguments={"order_id": "HP-2"}),
        ToolCall(id="bad", name="lookup_order", arguments={"order_id": "17"}),
        ToolCall(id="nope", name="refund", arguments={}),
    ]
    start = time.perf_counter()
    results = asyncio.run(exercises.run_calls([lookup_order, slow_carrier], calls, 0.4))
    elapsed = time.perf_counter() - start
    assert elapsed < 0.75  # concurrent: about 0.2 s of lookups (+ the slow thread finishing)
    assert [m.tool_call_id for m in results] == ["slow", "a", "b", "bad", "nope"]
    assert all(m.role == "tool" for m in results)
    timeout = json.loads(results[0].content)
    assert timeout["error"] == "timeout" and timeout["retryable"] is True
    assert results[0].name == "slow_carrier"
    assert json.loads(results[1].content)["order_id"] == "HP-1"
    assert "HP-100231" in results[3].content and "unknown tool" in results[4].content


def test_tool_loop(exercises: ModuleType):
    fixed = FakeLLM(
        [
            ChatResponse(
                tool_calls=[
                    ToolCall(id="1", name="lookup_order", arguments={"order_id": "HP-1"}),
                    ToolCall(id="2", name="lookup_order", arguments={"order_id": "17"}),
                ]
            ),
            FakeLLM.tool_call("lookup_order", "3", order_id="HP-17"),
            "HP-1 and HP-17 have shipped.",
        ]
    )
    messages = [Message.user("Where are HP-1 and 17?")]
    assert exercises.tool_loop(fixed, [lookup_order], messages, 5) == (
        "HP-1 and HP-17 have shipped.",
        3,
        "answered",
    )
    assert len(messages) == 1
    sent = fixed.calls[1]["messages"]
    assert [m.role for m in sent] == ["user", "assistant", "tool", "tool"]
    assert "HP-100231" in sent[3].content and fixed.calls[0]["tools"]

    stuck = FakeLLM([FakeLLM.tool_call("lookup_order", str(n), order_id="HP-1") for n in range(5)])
    assert exercises.tool_loop(stuck, [lookup_order], messages, 5) == ("", 2, "repeated_call")

    twice = FakeLLM(
        [
            ChatResponse(
                content="checking",
                tool_calls=[
                    ToolCall(id="1", name="lookup_order", arguments={"order_id": "HP-1"}),
                    ToolCall(id="2", name="lookup_order", arguments={"order_id": "HP-1"}),
                ],
            )
        ]
    )
    assert exercises.tool_loop(twice, [lookup_order], messages, 5) == (
        "checking",
        1,
        "repeated_call",
    )

    endless = FakeLLM(
        [FakeLLM.tool_call("lookup_order", str(n), order_id=f"HP-{n}") for n in range(5)]
    )
    assert exercises.tool_loop(endless, [lookup_order], messages, 2) == ("", 2, "max_rounds")
