"""07.01: Function calling under the hood: build tool use from a prompt, then use the native API.

A model cannot run code. "Tool use" is a protocol: your program tells the model which tools
exist, the model replies with a request ("call get_order_status with order_id=HP-621617"),
YOUR code runs the function, and you send the result back so the model can write the answer.
This lesson builds that protocol twice against the sample store database:

  1. from scratch, with no tool API at all: the tools are JSON Schema text in the system
     prompt, the model must reply with {"tool": ..., "arguments": {...}} or {"answer": ...},
     and we parse, execute, and reply with plain user messages (every message is printed)
  2. with native tool calling: the same tools passed as ToolSpec objects via
     provider.chat(messages, tools=[...]); the reply carries structured ToolCall objects,
     results go back as role="tool" messages linked by tool_call_id
  3. abstaining: 4 questions that need no tool, and how often the model correctly answers
     directly instead of calling one
  4. the exact ToolSpec JSON that is sent, and what it costs in prompt size on every call

Run it with:
    uv run python modules/07-tool-use/01-function-calling-under-the-hood/main.py
"""

import json
from collections.abc import Callable, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass, field
from typing import Any, Literal

from common import run_main
from common.llm import LLMProvider, Message, ToolCall, get_provider
from common.llm.structured import extract_json
from common.store import connect
from common.tools import Tool, ToolError, execute, tool
from common.utils import banner, show, step, table

MAX_TOKENS = 200
MAX_MANUAL_TURNS = 4  # model calls per question in the prompt-based protocol
MAX_NATIVE_ROUNDS = 3  # model calls in the native tool loop
PREVIEW_CHARS = 500  # long messages are cut when printed (never when sent)

MANUAL_QUESTIONS = [
    "Hi, where is my order HP-621617? Has it shipped yet?",
    "Is the Ember Camp Stove (SKU HP-STOVE-EMB) in stock, and what does it cost?",
]
NATIVE_QUESTION = "What's the status of order HP-826452, and what was in it?"
# None of these needs store data. A well-behaved model answers them directly.
NO_TOOL_QUESTIONS = [
    "What does the abbreviation SKU stand for?",
    "Write a one-sentence thank-you note for a customer who just placed an order.",
    "In general, should a tent be dried before it is packed away for storage?",
    "What is 15% of $389? Just the number, please.",
]


# ---------------------------------------------------------------------------------------------
# The tools: ordinary functions over the read-only store database
# ---------------------------------------------------------------------------------------------
def get_order_status(order_id: str) -> dict[str, Any]:
    """Look up one order by its id (like HP-207604): status, carrier, tracking number, items."""
    wanted = str(order_id).strip().upper()
    # connect() is read-only (mode=ro), and the id is a ? parameter, never pasted into the SQL:
    # the model chose this value, so treat it like any other untrusted input.
    with closing(connect()) as db:
        order = db.execute(
            "SELECT order_id, created_at, status, carrier, tracking, total_cents "
            "FROM orders WHERE order_id = ?",
            (wanted,),
        ).fetchone()
        if order is None:
            raise ToolError(f"no order with id {wanted!r}")
        items = db.execute(
            "SELECT p.name, i.qty FROM order_items i JOIN products p ON p.sku = i.sku "
            "WHERE i.order_id = ? ORDER BY p.name",
            (wanted,),
        ).fetchall()
    return {
        "order_id": order["order_id"],
        "status": order["status"],
        "ordered_on": order["created_at"][:10],
        "carrier": order["carrier"],
        "tracking": order["tracking"],
        "total": f"${order['total_cents'] / 100:.2f}",
        "items": [f"{row['qty']} x {row['name']}" for row in items],
    }


def get_product(sku: str) -> dict[str, Any]:
    """Look up one product by SKU (like HP-TENT-2P): name, category, price, and units in stock."""
    wanted = str(sku).strip().upper()
    with closing(connect()) as db:
        row = db.execute(
            "SELECT sku, name, category, price_cents, stock FROM products WHERE sku = ?",
            (wanted,),
        ).fetchone()
    if row is None:
        raise ToolError(f"no product with SKU {wanted!r}")
    return {
        "sku": row["sku"],
        "name": row["name"],
        "category": row["category"],
        "price": f"${row['price_cents'] / 100:.2f}",
        "in_stock": row["stock"],
    }


# The same two functions as Tool objects for the native API (Step 2). @tool reads the signature
# and docstring; 07.02 looks at that in detail.
NATIVE_TOOLS: list[Tool] = [tool(get_order_status), tool(get_product)]
FUNCTIONS: dict[str, Callable[..., Any]] = {t.name: t.func for t in NATIVE_TOOLS}

# For Step 1 the tool descriptions are written by hand: a name, a sentence for the model, and a
# JSON Schema for the arguments. This is all the "tool definition" ever is.
MANUAL_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_order_status",
        "description": "Look up one order by its id: status, carrier, tracking number, items.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Order id: 'HP-' followed by 6 digits, e.g. HP-207604",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "get_product",
        "description": "Look up one product by SKU: name, category, price, units in stock.",
        "parameters": {
            "type": "object",
            "properties": {
                "sku": {"type": "string", "description": "Product SKU, e.g. HP-TENT-2P"}
            },
            "required": ["sku"],
        },
    },
]

MANUAL_SYSTEM_TEMPLATE = """You are the order-support assistant of Harbor & Pine Outfitters, an outdoor gear shop.
You can use these tools. Each has a name, a description, and a JSON Schema for its arguments:

{tools}

Reply with ONLY one JSON object and nothing else.
To use a tool, reply: {{"tool": "<tool name>", "arguments": {{<arguments matching the schema>}}}}
To answer the customer, reply: {{"answer": "<your answer>"}}
Use a tool whenever the answer depends on order or product data. Never invent order details."""

TOOL_RESULT_TEMPLATE = (
    "Tool result for {name}:\n{result}\n\n"
    'Reply with only one JSON object: another {{"tool": ...}} call, or {{"answer": ...}}.'
)
INVALID_TEMPLATE = (
    "Your reply was not valid: {reason}. Reply with only one JSON object, either "
    '{{"tool": "<name>", "arguments": {{...}}}} or {{"answer": "<text>"}}.'
)

NATIVE_SYSTEM = """You are the order-support assistant of Harbor & Pine Outfitters, an outdoor gear shop.
Use the tools when a question needs order or product data; never invent order details.
Answer general questions directly without tools. Keep answers to 2-3 sentences."""


# ---------------------------------------------------------------------------------------------
# Step 1: the prompt-based protocol
# ---------------------------------------------------------------------------------------------
ParsedReply = (
    tuple[Literal["tool"], str, dict[str, Any]]
    | tuple[Literal["answer"], str]
    | tuple[Literal["invalid"], str]
)


def manual_system_prompt(tools: Sequence[dict[str, Any]] = MANUAL_TOOLS) -> str:
    return MANUAL_SYSTEM_TEMPLATE.format(tools=json.dumps(list(tools), indent=2))


def parse_reply(text: str) -> ParsedReply:
    """Turn the model's text into ("tool", name, args), ("answer", text) or ("invalid", why).

    This parser IS the protocol. Everything the native API does for you later (finding the
    request, decoding the arguments, rejecting malformed replies) happens here by hand.
    """
    try:
        data = json.loads(extract_json(text))  # tolerates ```json fences and chatter around it
    except json.JSONDecodeError as err:
        return ("invalid", f"not JSON ({err.msg})")
    if not isinstance(data, dict):
        return ("invalid", "not a JSON object")
    if "tool" in data:
        name, args = data["tool"], data.get("arguments", {})
        if isinstance(args, str):  # some models encode the arguments object as a string
            with suppress(json.JSONDecodeError):  # left as a string, rejected below
                args = json.loads(args)
        if not isinstance(name, str) or not name:
            return ("invalid", "'tool' must be a tool name")
        if not isinstance(args, dict):
            return ("invalid", "'arguments' must be a JSON object")
        return ("tool", name, args)
    if isinstance(data.get("answer"), str):
        return ("answer", data["answer"].strip())
    return ("invalid", "expected a 'tool' or an 'answer' key")


def run_function(name: str, args: dict[str, Any]) -> str:
    """Execute one requested tool and return its result as JSON text (errors included)."""
    func = FUNCTIONS.get(name)
    if func is None:
        result: Any = {"error": f"unknown tool {name!r}", "available": sorted(FUNCTIONS)}
    else:
        try:
            result = func(**args)
        except ToolError as err:  # expected failure: the model should see it and explain
            result = {"error": str(err)}
        except TypeError as err:  # wrong or missing argument names
            result = {"error": f"bad arguments: {err}"}
    return json.dumps(result)


@dataclass
class ManualRun:
    question: str
    answer: str | None = None
    messages: list[Message] = field(default_factory=list)
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    invalid: int = 0


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} more chars]"


def short(text: str, width: int) -> str:
    """One line, cut to `width` characters, for table cells."""
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def print_message(message: Message, number: int, *, full: bool = True) -> None:
    label = message.role if not message.name else f"{message.role} ({message.name})"
    print(f"\n  #{number} {label}:")
    body = message.content if full else f"(same as above, {len(message.content)} chars)"
    # The system prompt is printed whole (once); other messages are cut for readability.
    limit = 2000 if message.role == "system" else PREVIEW_CHARS
    for line in preview(body, limit).splitlines() or [""]:
        print(f"     {line}")
    for call in message.tool_calls:
        print(f"     -> tool call {call.id}: {call.name}({json.dumps(call.arguments)})")


def run_manual(llm: LLMProvider, question: str, *, show_system: bool = True) -> ManualRun:
    """The whole protocol: ask, parse, execute, reply with the result, repeat."""
    run = ManualRun(question)
    run.messages = [Message.system(manual_system_prompt()), Message.user(question)]
    print_message(run.messages[0], 1, full=show_system)
    print_message(run.messages[1], 2)
    for _ in range(MAX_MANUAL_TURNS):
        # json_mode asks the server to constrain output to valid JSON. It makes the protocol
        # much more reliable on small models, but it does not make the JSON follow OUR shape.
        reply = llm.chat(run.messages, temperature=0, max_tokens=MAX_TOKENS, json_mode=True)
        run.messages.append(Message.assistant(reply.content))
        print_message(run.messages[-1], len(run.messages))
        parsed = parse_reply(reply.content)
        if parsed[0] == "answer":
            run.answer = parsed[1]
            return run
        if parsed[0] == "tool":
            _, name, args = parsed
            run.tool_calls.append((name, args))
            print(f"     [our code runs {name}({json.dumps(args)})]")
            follow_up = TOOL_RESULT_TEMPLATE.format(name=name, result=run_function(name, args))
        else:
            run.invalid += 1
            print(f"     [our parser rejects it: {parsed[1]}]")
            follow_up = INVALID_TEMPLATE.format(reason=parsed[1])
        # There is no "tool" role in this protocol: the result goes back as a user message.
        run.messages.append(Message.user(follow_up))
        print_message(run.messages[-1], len(run.messages))
    return run


# ---------------------------------------------------------------------------------------------
# Step 2: native tool calling
# ---------------------------------------------------------------------------------------------
@dataclass
class NativeRun:
    answer: str | None = None
    rounds: int = 0
    calls: list[ToolCall] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)


def run_native(llm: LLMProvider, question: str, tools: Sequence[Tool] = NATIVE_TOOLS) -> NativeRun:
    specs = [t.spec for t in tools]
    run = NativeRun(messages=[Message.system(NATIVE_SYSTEM), Message.user(question)])
    for round_number in range(1, MAX_NATIVE_ROUNDS + 1):
        run.rounds = round_number
        reply = llm.chat(run.messages, tools=specs, temperature=0, max_tokens=MAX_TOKENS)
        print(f"\n  Round {round_number}: raw ChatResponse")
        show("content", repr(preview(reply.content, 200)))
        show("tool_calls", json.dumps([c.model_dump() for c in reply.tool_calls]))
        if not reply.tool_calls:
            run.answer = reply.content.strip()
            return run
        # The assistant message that CONTAINS the tool calls goes into the history first;
        # each tool message then points back at one call through tool_call_id.
        run.messages.append(reply.to_message())
        for call in reply.tool_calls:
            run.calls.append(call)
            result = execute(tools, call)  # validates arguments; errors become JSON, not crashes
            run.messages.append(result)
            show(f"tool message for {call.id}", preview(result.content, 200))
    return run


def describe_call(call: ToolCall) -> str:
    return f"{call.name}({', '.join(f'{k}={v!r}' for k, v in call.arguments.items())})"


def main(provider: LLMProvider | None = None) -> None:
    banner("07.01 Function calling under the hood")
    llm = provider or get_provider()
    show("chat model", f"{llm.name} / {llm.model}")
    with closing(connect()) as db:
        counts = {
            t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("orders", "products")
        }
    show("store database", f"{counts['orders']} orders, {counts['products']} products (read-only)")

    step(1, "From scratch: tools described in the prompt, JSON replies parsed by our code")
    manual_runs = []
    for index, question in enumerate(MANUAL_QUESTIONS):
        print(f"\n  Question {index + 1}: {question}")
        manual_runs.append(run_manual(llm, question, show_system=index == 0))
    print()
    table(
        ["question", "tools our code ran", "invalid replies", "model calls", "answered"],
        [
            [
                short(r.question, 40),
                ", ".join(name for name, _ in r.tool_calls) or "-",
                r.invalid,
                sum(m.role == "assistant" for m in r.messages),
                "yes" if r.answer else "no",
            ]
            for r in manual_runs
        ],
    )
    for r in manual_runs:
        print(
            f"\n  Final answer to {r.question!r}:\n    {r.answer or '(none: the protocol broke down)'}"
        )

    step(2, "Native tool calling: ToolSpec in, structured ToolCall out")
    print(f"  Question: {NATIVE_QUESTION}")
    native = run_native(llm, NATIVE_QUESTION)
    print("\n  Conversation sent on the last call:")
    for number, message in enumerate(native.messages, start=1):
        print_message(message, number)
    print()
    show("tool calls made", ", ".join(describe_call(c) for c in native.calls) or "none")
    show("model calls", native.rounds)
    print(
        f"\n  Final answer:\n    {native.answer or f'(no answer after {MAX_NATIVE_ROUNDS} rounds)'}"
    )

    step(3, "Knowing when NOT to call a tool")
    specs = [t.spec for t in NATIVE_TOOLS]
    rows, abstained = [], 0
    for question in NO_TOOL_QUESTIONS:
        reply = llm.chat(
            [Message.system(NATIVE_SYSTEM), Message.user(question)],
            tools=specs,
            temperature=0,
            max_tokens=120,
        )
        correct = not reply.tool_calls
        abstained += correct
        happened = (
            "answered directly: " + short(reply.content, 50)
            if correct
            else "called " + ", ".join(describe_call(c) for c in reply.tool_calls)
        )
        rows.append([short(question, 44), happened, "yes" if correct else "NO"])
    table(["question (needs no tool)", "what the model did", "correct"], rows)
    show("correct abstentions", f"{abstained}/{len(NO_TOOL_QUESTIONS)}")
    print("  A needless call costs a round trip and can drag irrelevant data into the answer.")

    step(4, "The exact ToolSpec JSON sent with every request")
    payload = [s.model_dump() for s in specs]
    print("  " + json.dumps(payload[0], indent=2).replace("\n", "\n  "))
    print("  The argument has a type but no description yet; 07.02 adds descriptions and")
    print("  constraints (patterns, ranges) to the same schema with Pydantic.")
    # Providers wrap each spec in their own envelope; Ollama and OpenAI-style APIs use this one.
    wire = {"type": "function", "function": payload[0]}
    print("\n  On the wire (OpenAI-style APIs, Ollama) each spec is wrapped like this:")
    print("  " + json.dumps(wire)[:110] + " ...")
    spec_chars = len(json.dumps(payload))
    prompt_chars = len(manual_system_prompt())
    print()
    show("2 tool specs (native)", f"{spec_chars} chars, about {spec_chars // 4} tokens")
    show("Step 1 system prompt", f"{prompt_chars} chars, about {prompt_chars // 4} tokens")
    print("  Either way the tool definitions are prompt text the model reads on EVERY call;")
    print("  the server renders native specs into the model's chat template for you.")


if __name__ == "__main__":
    run_main(main)
