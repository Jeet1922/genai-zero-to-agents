"""07.02: Tools with Pydantic: typed signatures become JSON Schema, validation, and better choices.

Five realistic support tools over the sample store database, each an ordinary typed function
under @tool (common/tools.py). The type hints carry the contract: Annotated[str,
Field(pattern=...)] for ids, Literal for statuses and reasons, Field(ge=, le=) for ranges.
From that one source the decorator builds the JSON Schema the model reads AND the Pydantic
model that checks the model's arguments before any code runs. The lesson shows:

  1. the generated JSON Schemas, and how the docstring's first paragraph becomes the
     description the model reads (the rest of the docstring stays for humans)
  2. validation: bad arguments a model really produces (an id without its prefix, limit=50,
     status="Delivered") become error tool messages the model can read and fix, never crashes
  3. an A/B test: the same tools with vague vs. precise descriptions on 6 questions, counting
     how often the model picks the right tool
  4. a full answer loop (max 4 rounds) on 4 realistic questions, including a return request
     that is written to an in-memory list, never to the database

Run it with:
    uv run python modules/07-tool-use/02-tools-with-pydantic/main.py
"""

import dataclasses
import json
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints

from common import run_main
from common.llm import LLMProvider, Message, ToolCall, get_provider
from common.store import connect
from common.tools import Tool, ToolError, execute, tool
from common.utils import banner, show, step, table

MAX_ROUNDS = 4
MAX_TOKENS = 180
SELECT_MAX_TOKENS = 80  # Step 3 only needs the first reply: which tool, if any
PREVIEW_CHARS = 150

SYSTEM_PROMPT = """You are the support assistant of Harbor & Pine Outfitters, an outdoor gear shop.
Use the tools to look up orders, customers, products, and stock; never guess store data.
If a tool returns an error, fix the arguments and try again, or explain the problem.
Answer in 2-3 short sentences. Prices are in US dollars."""

# ---------------------------------------------------------------------------------------------
# Argument types: write the constraint once, reuse it in every tool
# ---------------------------------------------------------------------------------------------
ORDER_ID_PATTERN = r"^HP-\d{6}$"
SKU_PATTERN = r"^HP-[A-Z0-9]+(?:-[A-Z0-9]+)*$"
CUSTOMER_ID_PATTERN = r"^C-\d{4}$"

# Field(description=...) inside Annotated ends up in the JSON Schema next to the type, so the
# model reads "Order id: 'HP-' followed by 6 digits" right where it fills in the value.
OrderId = Annotated[
    str,
    Field(
        pattern=ORDER_ID_PATTERN,
        description="Order id: 'HP-' followed by 6 digits, e.g. HP-207604.",
    ),
]
Sku = Annotated[
    str,
    Field(pattern=SKU_PATTERN, description="Product SKU in capitals, e.g. HP-TENT-2P."),
]
CustomerId = Annotated[
    str,
    Field(
        pattern=CUSTOMER_ID_PATTERN,
        description="Customer id: 'C-' followed by 4 digits, e.g. C-1016.",
    ),
]
StatusFilter = Annotated[
    Literal["any", "pending", "shipped", "delivered", "cancelled", "returned"],
    Field(description="Only orders with this status, or 'any' for all orders."),
]
Limit = Annotated[int, Field(ge=1, le=20, description="Maximum number of orders to return (1-20).")]
Quantity = Annotated[
    int, Field(ge=1, le=50, description="How many units the customer wants (1-50).")
]
ReturnReason = Annotated[
    Literal["wrong_size", "damaged", "defective", "not_as_described", "changed_mind"],
    Field(description="Why the customer is returning the items."),
]
ReturnItems = Annotated[
    list[Annotated[str, StringConstraints(pattern=SKU_PATTERN)]],
    Field(
        min_length=1,
        max_length=10,
        description='SKUs of the items to return, e.g. ["HP-SHELL-HRB"].',
    ),
]


def dollars(cents: int) -> str:
    return f"${cents / 100:.2f}"


# ---------------------------------------------------------------------------------------------
# The five tools. Read-only ones query SQLite through common.store.connect() (mode=ro).
# ---------------------------------------------------------------------------------------------
@tool
def get_order_status(order_id: OrderId) -> dict[str, Any]:
    """Look up ONE order by its order id: status, order date, carrier, tracking number, total,
    and items. Use it for "where is my order" and "what was in my order" questions.

    Implementation note for maintainers (not sent to the model): joins orders and order_items
    through a read-only connection. By the time this body runs, Pydantic has already checked
    that order_id matches ^HP-\\d{6}$, so the body only handles "well-formed but unknown".
    """
    with closing(connect()) as db:
        order = db.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if order is None:
            raise ToolError(f"no order with id {order_id}")
        items = db.execute(
            "SELECT i.sku, p.name, i.qty FROM order_items i JOIN products p ON p.sku = i.sku "
            "WHERE i.order_id = ? ORDER BY p.name",
            (order_id,),
        ).fetchall()
    return {
        "order_id": order_id,
        "status": order["status"],
        "ordered_on": order["created_at"][:10],
        "carrier": order["carrier"],
        "tracking": order["tracking"],
        "total": dollars(order["total_cents"]),
        "items": [{"sku": r["sku"], "name": r["name"], "qty": r["qty"]} for r in items],
    }


@tool
def list_customer_orders(
    customer_id: CustomerId, status: StatusFilter = "any", limit: Limit = 5
) -> dict[str, Any]:
    """List one customer's orders, newest first, by customer id, optionally only those with one
    status. Use it when the customer gives their customer id but no order id."""
    with closing(connect()) as db:
        customer = db.execute(
            "SELECT name, tier FROM customers WHERE customer_id = ?", (customer_id,)
        ).fetchone()
        if customer is None:
            raise ToolError(f"no customer with id {customer_id}")
        rows = db.execute(
            "SELECT order_id, created_at, status, total_cents FROM orders "
            "WHERE customer_id = ? AND (? = 'any' OR status = ?) "
            "ORDER BY created_at DESC LIMIT ?",
            (customer_id, status, status, limit),
        ).fetchall()
    return {
        "customer_id": customer_id,
        "customer": customer["name"],
        "tier": customer["tier"],
        "status_filter": status,
        "orders": [
            {
                "order_id": r["order_id"],
                "ordered_on": r["created_at"][:10],
                "status": r["status"],
                "total": dollars(r["total_cents"]),
            }
            for r in rows
        ],
    }


@tool
def get_product(sku: Sku) -> dict[str, Any]:
    """Get a product's catalog details by SKU: name, category, and price. Use it for price and
    product questions. It does not report stock; use check_stock for availability."""
    with closing(connect()) as db:
        row = db.execute(
            "SELECT sku, name, category, price_cents FROM products WHERE sku = ?", (sku,)
        ).fetchone()
    if row is None:
        raise ToolError(f"no product with SKU {sku}")
    return {
        "sku": sku,
        "name": row["name"],
        "category": row["category"],
        "price": dollars(row["price_cents"]),
    }


@tool
def check_stock(sku: Sku, quantity: Quantity = 1) -> dict[str, Any]:
    """Check whether a quantity of one product (by SKU) is in stock right now: units available
    and whether the request can be filled today."""
    with closing(connect()) as db:
        row = db.execute("SELECT name, stock FROM products WHERE sku = ?", (sku,)).fetchone()
    if row is None:
        raise ToolError(f"no product with SKU {sku}")
    return {
        "sku": sku,
        "name": row["name"],
        "requested": quantity,
        "available": row["stock"],
        "can_fill": row["stock"] >= quantity,
    }


def make_return_tool(desk: list[dict[str, Any]]) -> Tool:
    """Build create_return_request around a list it appends to.

    The only tool that changes anything gets its storage passed in: no global mutable state,
    tests hand it a fresh list, and the database stays read-only. In production this would
    call the returns service's API.
    """

    @tool
    def create_return_request(
        order_id: OrderId, reason: ReturnReason, items: ReturnItems
    ) -> dict[str, Any]:
        """Start a return for items from a DELIVERED order and get a return authorization
        number (RA-...). Only call it when the customer clearly asks to return or send back
        specific items."""
        with closing(connect()) as db:
            order = db.execute(
                "SELECT status FROM orders WHERE order_id = ?", (order_id,)
            ).fetchone()
            if order is None:
                raise ToolError(f"no order with id {order_id}")
            in_order = {
                r["sku"]
                for r in db.execute("SELECT sku FROM order_items WHERE order_id = ?", (order_id,))
            }
        # Business rules live in the body; the schema only guarantees well-formed input.
        if order["status"] != "delivered":
            raise ToolError(
                f"order {order_id} is {order['status']}; only delivered orders can be returned"
            )
        missing = [sku for sku in items if sku not in in_order]
        if missing:
            raise ToolError(
                f"{', '.join(missing)} not in order {order_id}; it contains {', '.join(sorted(in_order))}"
            )
        already = {sku for r in desk if r["order_id"] == order_id for sku in r["items"]}
        if repeated := sorted(already & set(items)):
            raise ToolError(f"a return for {', '.join(repeated)} on {order_id} already exists")
        record = {
            "return_id": f"RA-{10001 + len(desk)}",
            "order_id": order_id,
            "items": sorted(set(items)),
            "reason": reason,
            "status": "submitted",
            "next_step": "A prepaid label has been emailed; refunds follow inspection.",
        }
        desk.append(record)
        return record

    return create_return_request


def build_tools(desk: list[dict[str, Any]]) -> list[Tool]:
    return [
        get_order_status,
        list_customer_orders,
        get_product,
        check_stock,
        make_return_tool(desk),
    ]


# ---------------------------------------------------------------------------------------------
# Step 2 inputs: argument mistakes small models really make
# ---------------------------------------------------------------------------------------------
BAD_CALLS = [
    ("id without its prefix", ToolCall(id="c1", name="get_order_status", arguments={"order_id": "207604"})),
    ("limit out of range", ToolCall(id="c2", name="list_customer_orders", arguments={"customer_id": "C-1016", "limit": 50})),
    ("status not in the enum", ToolCall(id="c3", name="list_customer_orders", arguments={"customer_id": "C-1016", "status": "Delivered"})),
    ("product name, not a SKU", ToolCall(id="c4", name="check_stock", arguments={"sku": "Ember Camp Stove"})),
    ("missing required argument", ToolCall(id="c5", name="create_return_request", arguments={"order_id": "HP-207604", "reason": "wrong_size"})),
    ("well-formed, unknown order", ToolCall(id="c6", name="get_order_status", arguments={"order_id": "HP-000000"})),
    ("business rule: not delivered", ToolCall(id="c7", name="create_return_request", arguments={"order_id": "HP-621617", "reason": "wrong_size", "items": ["HP-SHELL-HRB"]})),
    ("string '4' is coerced to 4", ToolCall(id="c8", name="check_stock", arguments={"sku": "HP-STOVE-EMB", "quantity": "4"})),
]  # fmt: skip

# ---------------------------------------------------------------------------------------------
# Step 3 inputs: vague descriptions vs. the precise docstrings above
# ---------------------------------------------------------------------------------------------
VAGUE_DESCRIPTIONS = {
    "get_order_status": "Gets an order.",
    "list_customer_orders": "Gets orders.",
    "get_product": "Product.",
    "check_stock": "Stock.",
    "create_return_request": "Returns.",
}
SELECTION_QUESTIONS = [
    ("Where is my order HP-621617 right now?", "get_order_status"),
    ("I'm customer C-1016. Show me my last 3 delivered orders.", "list_customer_orders"),
    ("How much does the Ridgeline 2P Tent (HP-TENT-2P) cost?", "get_product"),
    ("Can I buy 4 Ember Camp Stoves (HP-STOVE-EMB) today, or are you out?", "check_stock"),
    ("The Harbor Rain Shell from order HP-207604 is too small. I want to send it back.", "create_return_request"),
    ("Customer C-1029 here: have any of my orders been returned?", "list_customer_orders"),
]  # fmt: skip

LOOP_QUESTIONS = [
    "Hi, I'm customer C-1029. Do I have any orders that haven't shipped yet?",
    "I'd like 2 Ember Camp Stoves (HP-STOVE-EMB). Do you have enough, and what would they cost?",
    "Order HP-207604: the Harbor Rain Shell (HP-SHELL-HRB) is the wrong size. Please start a return for it.",
    "Where is order HP-597872, and when did I place it?",
]


def with_descriptions(tools: Sequence[Tool], descriptions: dict[str, str]) -> list[Tool]:
    """Same functions and schemas, different description text. Tool is a frozen dataclass."""
    return [
        dataclasses.replace(t, description=descriptions.get(t.name, t.description)) for t in tools
    ]


def first_tool_choice(llm: LLMProvider, tools: Sequence[Tool], question: str) -> str:
    reply = llm.chat(
        [Message.system(SYSTEM_PROMPT), Message.user(question)],
        tools=[t.spec for t in tools],
        temperature=0,
        max_tokens=SELECT_MAX_TOKENS,
    )
    return reply.tool_calls[0].name if reply.tool_calls else "(no tool)"


# ---------------------------------------------------------------------------------------------
# Step 4: the answer loop
# ---------------------------------------------------------------------------------------------
@dataclass
class LoopResult:
    question: str
    answer: str | None = None
    rounds: int = 0
    calls: list[tuple[ToolCall, Message]] = field(default_factory=list)

    @property
    def errors(self) -> int:
        return sum('"error"' in result.content for _, result in self.calls)


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def describe_call(call: ToolCall) -> str:
    return f"{call.name}({', '.join(f'{k}={v!r}' for k, v in call.arguments.items())})"


def summarize_calls(calls: Sequence[tuple[ToolCall, Message]]) -> str:
    """["a", "a", "b"] -> "a x2, b"."""
    counts = Counter(call.name for call, _ in calls)
    return ", ".join(name if n == 1 else f"{name} x{n}" for name, n in counts.items()) or "-"


def answer_with_tools(
    llm: LLMProvider, tools: Sequence[Tool], question: str, max_rounds: int = MAX_ROUNDS
) -> LoopResult:
    """Call the model with tools until it answers in plain text or max_rounds is reached."""
    result = LoopResult(question)
    messages = [Message.system(SYSTEM_PROMPT), Message.user(question)]
    specs = [t.spec for t in tools]
    for round_number in range(1, max_rounds + 1):
        result.rounds = round_number
        reply = llm.chat(messages, tools=specs, temperature=0, max_tokens=MAX_TOKENS)
        if not reply.tool_calls:
            result.answer = reply.content.strip()
            return result
        messages.append(reply.to_message())
        for call in reply.tool_calls:
            tool_message = execute(tools, call)  # validation errors come back as JSON text
            messages.append(tool_message)
            result.calls.append((call, tool_message))
            print(f"    round {round_number}: {preview(describe_call(call), 90)}")
            print(f"      -> {preview(tool_message.content, 110)}")
    return result


def count_returned_orders() -> int:
    with closing(connect()) as db:
        return int(
            db.execute("SELECT COUNT(*) FROM orders WHERE status = 'returned'").fetchone()[0]
        )


def main(provider: LLMProvider | None = None) -> None:
    banner("07.02 Tools with Pydantic")
    llm = provider or get_provider()
    show("chat model", f"{llm.name} / {llm.model}")
    desk: list[dict[str, Any]] = []  # where create_return_request "writes"
    tools = build_tools(desk)

    step(1, "Typed functions become JSON Schemas")
    table(
        ["tool", "parameters (required*)", "description the model reads"],
        [
            [
                t.name,
                ", ".join(
                    name + ("*" if name in t.spec.parameters.get("required", []) else "")
                    for name in t.spec.parameters["properties"]
                ),
                preview(t.description, 56),
            ]
            for t in tools
        ],
    )
    print("\n  Generated schema for list_customer_orders (pattern, enum, range, defaults):")
    print("  " + json.dumps(list_customer_orders.spec.parameters, indent=2).replace("\n", "\n  "))
    print("\n  create_return_request.items (an array whose items carry the SKU pattern):")
    print("  " + json.dumps(tools[-1].spec.parameters["properties"]["items"]))
    print("\n  Docstring -> description: only the FIRST paragraph is sent to the model.")
    docstring = (get_order_status.func.__doc__ or "").strip().split("\n\n")
    show("paragraphs in the docstring", len(docstring))
    show("sent as description", preview(get_order_status.description, 70))
    show("kept for humans only", preview(docstring[-1], 70))

    step(2, "Validation: bad model arguments become error tool messages")
    for label, call in BAD_CALLS:
        message = execute(tools, call)  # never raises: every failure is JSON the model can read
        print(f"  {label}: {call.name}({json.dumps(call.arguments)})")
        print(f"    -> {preview(message.content, 160)}")
    print("  Pydantic rejects malformed input before the function runs; ToolError carries the")
    print("  business rules. Lax mode still accepts '4' for an int, as JSON clients often send.")

    step(3, "A/B: vague vs. precise descriptions, same 6 questions")
    variants = {"vague": with_descriptions(tools, VAGUE_DESCRIPTIONS), "precise": tools}
    choices: dict[str, list[str]] = {name: [] for name in variants}
    # One variant at a time: consecutive calls then share the same system prompt + tool specs,
    # and a local server can reuse that already-processed prefix instead of re-reading it.
    for name, variant in variants.items():
        for question, _ in SELECTION_QUESTIONS:
            choices[name].append(first_tool_choice(llm, variant, question))
        print(f"  {name}: asked all {len(SELECTION_QUESTIONS)} questions", flush=True)
    print()
    table(
        ["question", "expected", "vague picked", "precise picked"],
        [
            [
                preview(q, 38),
                expected,
                choices["vague"][i] + ("" if choices["vague"][i] == expected else " x"),
                choices["precise"][i] + ("" if choices["precise"][i] == expected else " x"),
            ]
            for i, (q, expected) in enumerate(SELECTION_QUESTIONS)
        ],
    )
    for name in variants:
        correct = sum(c == e for c, (_, e) in zip(choices[name], SELECTION_QUESTIONS, strict=True))
        show(f"{name}: correct tool", f"{correct}/{len(SELECTION_QUESTIONS)}")
    print("  The schemas were identical; only the description text changed. 'x' = wrong pick.")

    step(4, f"Full answer loop on {len(LOOP_QUESTIONS)} questions (max {MAX_ROUNDS} rounds each)")
    returned_before = count_returned_orders()
    results = []
    for question in LOOP_QUESTIONS:
        print(f"\n  Q: {question}")
        result = answer_with_tools(llm, tools, question)
        results.append(result)
        if result.answer is None:
            print(f"    (stopped after {MAX_ROUNDS} rounds without a final answer)")
        else:
            print(f"    A: {preview(result.answer or '(empty answer)', 300)}")
    print()
    table(
        ["question", "rounds", "tools called", "error results", "answered"],
        [
            [
                preview(r.question, 40),
                r.rounds,
                summarize_calls(r.calls),
                r.errors,
                "yes" if r.answer else "no",
            ]
            for r in results
        ],
    )
    print()
    show("return requests created", len(desk))
    for record in desk:
        show(
            f"  {record['return_id']}",
            f"{record['order_id']} {record['items']} ({record['reason']})",
        )
    show("returned orders in the DB", f"{returned_before} before, {count_returned_orders()} after")
    print("  The return lives in an in-memory list; the database was only ever opened read-only.")


if __name__ == "__main__":
    run_main(main)
