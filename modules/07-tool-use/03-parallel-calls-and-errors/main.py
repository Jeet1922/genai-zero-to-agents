"""07.03: Parallel tool calls, timeouts, and error feedback.

A support assistant gets "What's the status of orders A, B and C?". The model can answer with
three tool calls in ONE response. This lesson shows how to handle that response properly:

  1. run the calls concurrently with asyncio (each simulated lookup takes 0.3 s) and compare
     sequential vs. asyncio.gather timing
  2. answer every call with one tool message carrying the matching tool_call_id, in any order
  3. wrap every call in asyncio.wait_for, so a slow carrier API becomes a JSON error
     {"error": "timeout", "retryable": true} instead of a hung agent
  4. turn tool failures (ToolError, invalid arguments, unknown tool) into JSON the model reads,
     and watch a scripted model, then the real model, recover from a malformed order id
  5. stop a stuck model with a guard: the same tool called twice with the same arguments ends
     the loop, and max_rounds caps everything else

Run it with:
    uv run python modules/07-tool-use/03-parallel-calls-and-errors/main.py
"""

import asyncio
import json
import re
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from common import run_main
from common.llm import ChatResponse, FakeLLM, LLMProvider, Message, ToolCall, get_provider
from common.tools import Tool, ToolError, execute, tool
from common.utils import banner, show, step, table

MAX_ROUNDS = 5
MAX_TOKENS = 220

SYSTEM_PROMPT = """You are the order-support assistant of an outdoor gear shop.
Use the tools to look up orders; never guess an order's status.
You may call several tools in one reply when you need several lookups.
If a tool returns an error, read it: fix your call and try again, or explain the problem
to the customer. Keep the final answer short: one line per order."""

StopReason = Literal["answered", "repeated_call", "max_rounds"]


@dataclass(frozen=True)
class Timing:
    """Simulated latencies. Tests pass much smaller numbers so they run in milliseconds."""

    latency_s: float = 0.3  # one order lookup in the order service
    timeout_s: float = 1.0  # how long we wait for ANY single tool call
    carrier_delay_s: float = 2.0  # the carrier's tracking API is slower than our timeout


# ---------------------------------------------------------------------------------------------
# The "order service": a snapshot of the sample database behind a slow, fake network call
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OrderBackend:
    """Orders loaded once from SQLite, served with simulated network latency.

    Why a snapshot instead of querying SQLite inside the tool? The tools below run in worker
    threads (asyncio.to_thread), and a sqlite3 connection refuses, by default, to be used from
    a thread other than the one that created it. A real order service would be an HTTP API,
    which has no such problem; the snapshot stands in for it.
    """

    orders: dict[str, dict[str, Any]]
    timing: Timing = field(default_factory=Timing)

    @classmethod
    def load(cls, conn: sqlite3.Connection, timing: Timing | None = None) -> "OrderBackend":
        rows = conn.execute(
            """
            SELECT o.order_id, o.created_at, o.status, o.carrier, o.tracking, o.total_cents,
                   c.name AS customer, COALESCE(SUM(i.qty), 0) AS items
            FROM orders o
            JOIN customers c ON c.customer_id = o.customer_id
            LEFT JOIN order_items i ON i.order_id = o.order_id
            GROUP BY o.order_id
            ORDER BY o.created_at DESC
            """
        ).fetchall()
        orders = {str(r["order_id"]): dict(r) for r in rows}
        return cls(orders=orders, timing=timing or Timing())

    @property
    def example_id(self) -> str:
        return next(iter(self.orders), "unknown")

    def pick_orders(self, n: int = 3) -> list[str]:
        """Prefer orders with different statuses and a tracking number, so answers differ."""
        chosen: list[str] = []
        seen_status: set[str] = set()
        for oid, row in self.orders.items():
            if row["status"] not in seen_status and row["tracking"]:
                chosen.append(oid)
                seen_status.add(row["status"])
            if len(chosen) == n:
                return chosen
        for oid in self.orders:  # not enough variety: fill up with any orders
            if oid not in chosen:
                chosen.append(oid)
            if len(chosen) == n:
                break
        return chosen


def id_shape(order_id: str) -> str:
    """'HP-104233' -> 'HP-999999': the format of an id, with every digit replaced by 9."""
    return re.sub(r"\d", "9", order_id.strip().upper())


def malformed(order_id: str) -> str:
    """How customers really type ids: '104233' instead of 'HP-104233'."""
    digits = re.sub(r"\D", "", order_id)
    return digits if digits and digits != order_id else f"#{order_id}"


def make_tools(backend: OrderBackend) -> list[Tool]:
    """Build the tools as closures over the backend, so the model never sees it as a parameter."""

    @tool
    def get_order_status(order_id: str) -> dict[str, Any]:
        """Look up one order by its id: status, carrier, tracking number, total and item count.

        Call it once per order; several calls can run at the same time.
        """
        time.sleep(backend.timing.latency_s)  # the simulated network round trip
        wanted = order_id.strip().upper()
        if id_shape(wanted) != id_shape(backend.example_id):
            # An EXPECTED failure: raise ToolError with a message written for the model. It
            # says what was wrong AND what a correct value looks like, so the model can retry.
            raise ToolError(
                f"'{order_id}' is not a valid order id. Order ids look like "
                f"'{backend.example_id}'. Fix the format and call the tool again."
            )
        row = backend.orders.get(wanted)
        if row is None:
            raise ToolError(f"No order with id '{order_id}'. Ask the customer to check it.")
        return {
            "order_id": row["order_id"],
            "status": row["status"],
            "carrier": row["carrier"],
            "tracking": row["tracking"],
            "total": f"${row['total_cents'] / 100:,.2f}",
            "items": row["items"],
            "placed": str(row["created_at"])[:10],
        }

    @tool
    def track_shipment(tracking_number: str) -> dict[str, Any]:
        """Ask the carrier for the latest scan of a shipment, by tracking number."""
        time.sleep(backend.timing.carrier_delay_s)  # third-party APIs are slow and unreliable
        for row in backend.orders.values():
            if row["tracking"] == tracking_number:
                return {"tracking": tracking_number, "carrier": row["carrier"], "last_scan": "?"}
        raise ToolError(f"The carrier has no shipment '{tracking_number}'.")

    return [get_order_status, track_shipment]


# ---------------------------------------------------------------------------------------------
# Executing tool calls: one error format, concurrency, timeouts
# ---------------------------------------------------------------------------------------------
def error_payload(kind: str, message: str, retryable: bool) -> str:
    """The one JSON shape every tool failure takes, so the model always knows where to look.

    `retryable` tells the model (and your own loop) whether trying again can help: a timeout
    can succeed next time; "order does not exist" will not.
    """
    return json.dumps({"error": kind, "message": message, "retryable": retryable})


async def run_one(tools: Sequence[Tool], call: ToolCall, timeout_s: float) -> Message:
    """Run one call in a worker thread, giving up after timeout_s seconds.

    `execute` (from 07.02) already turns ToolError, invalid arguments and unknown tools into
    JSON. The tools are ordinary blocking functions, so asyncio.to_thread runs each in a
    thread and the event loop can wait on many at once.

    asyncio.wait_for stops the WAITING, not the work: Python cannot kill a thread, so a
    timed-out call keeps running in the background until it returns. For real network calls,
    also set the HTTP client's own timeout so the work itself is abandoned.
    """
    try:
        return await asyncio.wait_for(asyncio.to_thread(execute, tools, call), timeout_s)
    except TimeoutError:
        content = error_payload(
            "timeout", f"{call.name} did not answer within {timeout_s:g} s.", retryable=True
        )
        return Message.tool(content, tool_call_id=call.id, name=call.name)


async def run_parallel(
    tools: Sequence[Tool], calls: Sequence[ToolCall], timeout_s: float
) -> list[Message]:
    """Start every call at once and return the tool messages in the order they FINISH.

    Completion order is fine: providers match results to calls by tool_call_id, not by
    position. What is NOT fine is a missing result: every call in the assistant message needs
    exactly one tool message, or most providers reject the next request.
    """
    pending = [run_one(tools, call, timeout_s) for call in calls]
    return [await finished for finished in asyncio.as_completed(pending)]


def run_sequential(tools: Sequence[Tool], calls: Sequence[ToolCall]) -> list[Message]:
    return [execute(tools, call) for call in calls]


def call_key(call: ToolCall) -> tuple[str, str]:
    """Identity of a call for the repeat guard: name plus arguments in a canonical order."""
    return call.name, json.dumps(call.arguments, sort_keys=True, default=str)


# ---------------------------------------------------------------------------------------------
# The loop: model -> tool calls -> tool messages -> model ... with two stop guards
# ---------------------------------------------------------------------------------------------
@dataclass
class Round:
    number: int
    calls: list[ToolCall]
    results: dict[str, str]  # tool_call_id -> tool message content


@dataclass
class LoopResult:
    final_text: str
    rounds: int  # model calls made
    stopped_reason: StopReason
    trace: list[Round]
    messages: list[Message]
    tool_seconds: float


def tool_loop(
    llm: LLMProvider,
    tools: Sequence[Tool],
    messages: Sequence[Message],
    *,
    max_rounds: int = MAX_ROUNDS,
    timeout_s: float = 1.0,
) -> LoopResult:
    """Call the model until it answers in text, repeats itself, or runs out of rounds.

    A capable model asks for all three lookups in round 1. A small one may ask for one order
    per round; the loop handles both, because it simply keeps going while the model keeps
    asking. max_rounds bounds the cost when the model never stops.
    """
    conversation = list(messages)
    seen: set[tuple[str, str]] = set()
    trace: list[Round] = []
    tool_seconds = 0.0
    response = ChatResponse()
    for number in range(1, max_rounds + 1):
        response = llm.chat(
            conversation, tools=[t.spec for t in tools], temperature=0, max_tokens=MAX_TOKENS
        )
        if not response.tool_calls:
            return LoopResult(
                response.content, number, "answered", trace, conversation, tool_seconds
            )
        # Guard: an identical call (same tool, same arguments) already ran, so its answer is
        # already in the conversation. Asking again means the model is stuck in a loop;
        # running it again would cost time and money and change nothing. Stop here.
        keys = [call_key(c) for c in response.tool_calls]
        if any(k in seen for k in keys) or len(set(keys)) < len(keys):
            trace.append(Round(number, list(response.tool_calls), {}))
            return LoopResult(
                response.content, number, "repeated_call", trace, conversation, tool_seconds
            )
        seen.update(keys)
        conversation.append(response.to_message())
        start = time.perf_counter()
        results = asyncio.run(run_parallel(tools, response.tool_calls, timeout_s))
        tool_seconds += time.perf_counter() - start
        conversation.extend(results)
        trace.append(
            Round(
                number,
                list(response.tool_calls),
                {m.tool_call_id or "": m.content for m in results},
            )
        )
    return LoopResult(response.content, max_rounds, "max_rounds", trace, conversation, tool_seconds)


# ---------------------------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------------------------
def short(text: str, width: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def describe(call: ToolCall) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in call.arguments.items())
    return f"{call.name}({args})"


def print_trace(result: LoopResult) -> None:
    for rnd in result.trace:
        print(f"  round {rnd.number}: {len(rnd.calls)} tool call(s)")
        for call in rnd.calls:
            outcome = rnd.results.get(call.id, "(not executed: repeated call)")
            print(f"    -> {describe(call)}")
            print(f"       {short(outcome, 84)}")
    print(
        f"  round {result.rounds}: "
        + (
            "final answer"
            if result.stopped_reason == "answered"
            else f"stopped ({result.stopped_reason})"
        )
    )
    show("rounds (model calls)", result.rounds)
    show("stopped because", result.stopped_reason)
    show("time spent in tools", f"{result.tool_seconds:.2f} s")
    print("  final text:")
    for line in (result.final_text.strip() or "(empty)").splitlines():
        print(f"    {short(line, 100)}")


def recovering_model(ids: Sequence[str]) -> FakeLLM:
    """A scripted model that asks for three orders in one reply, one with a malformed id, then
    reads the error, retries with the corrected id, and answers. Deterministic, no network."""
    a, b, c = ids
    first = ChatResponse(
        tool_calls=[
            ToolCall(id="call_a", name="get_order_status", arguments={"order_id": a}),
            ToolCall(id="call_b", name="get_order_status", arguments={"order_id": b}),
            ToolCall(id="call_c", name="get_order_status", arguments={"order_id": malformed(c)}),
        ]
    )
    retry = FakeLLM.tool_call("get_order_status", "call_c2", order_id=c)
    return FakeLLM([first, retry, f"Here is the status of {a}, {b} and {c}."], model="scripted")


def stuck_model(order_id: str) -> FakeLLM:
    """A scripted model that asks for the same lookup again and again."""
    return FakeLLM(
        [FakeLLM.tool_call("get_order_status", f"call_{n}", order_id=order_id) for n in range(9)],
        model="stuck",
    )


def main(
    provider: LLMProvider | None = None,
    conn: sqlite3.Connection | None = None,
    timing: Timing | None = None,
) -> None:
    banner("07.03 Parallel tool calls, timeouts, and error feedback")
    timing = timing or Timing()

    step(1, "Load the orders and build two tools")
    if conn is None:
        from common.store import connect  # the sample shop database (scripts/build_sample_db.py)

        conn = connect(read_only=True)
    backend = OrderBackend.load(conn, timing)
    tools = make_tools(backend)
    ids = backend.pick_orders(3)
    if len(ids) < 3:
        print(
            "  The database needs at least 3 orders. Rebuild it: uv run python scripts/build_sample_db.py"
        )
        return
    show("orders in the database", len(backend.orders))
    show("order id format", f"{backend.example_id}  (shape {id_shape(backend.example_id)})")
    show("orders in the question", ", ".join(ids))
    for t in tools:
        show(f"tool {t.name}", short(t.description, 60))
    show(
        "simulated latency", f"lookup {timing.latency_s:g} s, carrier {timing.carrier_delay_s:g} s"
    )

    step(2, "One response, three tool calls: sequential vs. concurrent")
    # This is what a model's response looks like when it batches lookups: ONE assistant message
    # with several tool_calls. Here it is built by hand so the timing is deterministic.
    calls = [
        ToolCall(id=f"call_{n}", name="get_order_status", arguments={"order_id": oid})
        for n, oid in enumerate(ids, start=1)
    ]
    start = time.perf_counter()
    sequential = run_sequential(tools, calls)
    seq_s = time.perf_counter() - start
    start = time.perf_counter()
    parallel = asyncio.run(run_parallel(tools, calls, timing.timeout_s))
    par_s = time.perf_counter() - start
    table(
        ["strategy", "calls", "wall time", "why"],
        [
            ["sequential", len(calls), f"{seq_s:.2f} s", "waits for each lookup in turn"],
            [
                "asyncio (to_thread + as_completed)",
                len(calls),
                f"{par_s:.2f} s",
                "all lookups wait at the same time",
            ],
        ],
    )
    show("speed-up", f"{seq_s / par_s:.1f}x" if par_s else "n/a")
    print("\n  Tool messages, in the order they finished (matched by tool_call_id, not position):")
    by_id = {c.id: c for c in calls}
    for msg in parallel:
        call = by_id[msg.tool_call_id or ""]
        data = json.loads(msg.content)
        print(
            f"    tool_call_id={msg.tool_call_id}  {call.arguments['order_id']}: {data.get('status')}"
        )
    answered = {m.tool_call_id for m in parallel} == set(by_id)
    show("one result per call", "yes" if answered else "NO: the next request would fail")
    show(
        "same results both ways",
        sorted(m.content for m in sequential) == sorted(m.content for m in parallel),
    )

    step(3, f"Timeouts: the carrier API is slower than our {timing.timeout_s:g} s budget")
    tracking = backend.orders[ids[0]]["tracking"] or "1Z-UNKNOWN"
    slow_calls = [
        ToolCall(id="call_track", name="track_shipment", arguments={"tracking_number": tracking}),
        ToolCall(id="call_status", name="get_order_status", arguments={"order_id": ids[0]}),
    ]
    start = time.perf_counter()
    results = asyncio.run(run_parallel(tools, slow_calls, timing.timeout_s))
    waited = time.perf_counter() - start
    for msg in results:
        print(f"    {msg.name:<17} {short(msg.content, 120)}")
    show("total wait", f"{waited:.2f} s (includes the slow call's thread finishing)")
    print("  The fast lookup still succeeded: one slow dependency does not sink the whole turn.")

    step(4, "Error feedback: every failure becomes JSON the model can read")
    bad_calls = [
        (
            "ToolError (bad id format)",
            ToolCall(id="e1", name="get_order_status", arguments={"order_id": malformed(ids[2])}),
        ),
        ("validation (missing argument)", ToolCall(id="e2", name="get_order_status", arguments={})),
        (
            "validation (wrong type)",
            ToolCall(id="e3", name="get_order_status", arguments={"order_id": ["a", "b"]}),
        ),
        ("unknown tool", ToolCall(id="e4", name="cancel_order", arguments={"order_id": ids[2]})),
    ]
    errors = asyncio.run(run_parallel(tools, [c for _, c in bad_calls], timing.timeout_s))
    by_call = {m.tool_call_id: m.content for m in errors}
    for label, call in bad_calls:
        print(f"  {label}")
        print(f"    call:   {describe(call)}")
        print(f"    result: {short(by_call[call.id], 92)}")
    print("  None of these crash the program; each one is a message for the model to act on.")

    question = f"Hi, what's the status of my orders {ids[0]}, {ids[1]} and {malformed(ids[2])}?"
    messages = [Message.system(SYSTEM_PROMPT), Message.user(question)]

    step(5, "Scripted model: reads the error, fixes the id, answers")
    print(f"  customer: {question}")
    scripted = tool_loop(recovering_model(ids), tools, messages, timeout_s=timing.timeout_s)
    print_trace(scripted)

    llm = provider or get_provider()
    step(6, f"Real model ({llm.name} / {llm.model}): same question, max_rounds={MAX_ROUNDS}")
    real = tool_loop(llm, tools, messages, max_rounds=MAX_ROUNDS, timeout_s=timing.timeout_s)
    print_trace(real)
    calls_made = [c for rnd in real.trace for c in rnd.calls]
    batched = max((len(rnd.calls) for rnd in real.trace), default=0)
    retried = any(
        c.arguments.get("order_id") == ids[2] for rnd in real.trace[1:] for c in rnd.calls
    )
    show("tool calls in total", len(calls_made))
    show("most calls in one response", batched)
    show("recovered the malformed id", "yes" if retried else "no")
    if batched <= 1 and calls_made:
        print("  The model asked for one lookup per round; the loop still got there.")

    step(7, "Guard: the same call twice stops the loop")
    stuck = tool_loop(stuck_model(ids[0]), tools, messages, timeout_s=timing.timeout_s)
    print_trace(stuck)
    print("  Without the guard this model would burn all rounds repeating one lookup.")


if __name__ == "__main__":
    run_main(main)
