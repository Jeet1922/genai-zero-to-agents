"""07.03 exercises: error payloads, concurrent tool calls, and a guarded tool loop.
Check your work with:

uv run pytest modules/07-tool-use/03-parallel-calls-and-errors --target=exercises
"""

from collections.abc import Sequence

from common.llm import LLMProvider, Message, ToolCall
from common.tools import Tool


# Exercise 1 (easy)
def error_payload(kind: str, message: str, retryable: bool) -> str:
    """Return the JSON string every tool failure is reported with, for example:

        error_payload("timeout", "track_shipment did not answer within 1 s.", True)
        -> '{"error": "timeout", "message": "track_shipment did not answer within 1 s.",
             "retryable": true}'

    Keys exactly "error", "message", "retryable". `retryable` must be a JSON boolean.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
async def run_calls(
    tools: Sequence[Tool], calls: Sequence[ToolCall], timeout: float
) -> list[Message]:
    """Execute all `calls` CONCURRENTLY and return one tool message per call, in CALL order.

    - Run each call with common.tools.execute in a worker thread (asyncio.to_thread), so
      blocking tools overlap. Three 0.2 s tools must take about 0.2 s in total, not 0.6 s.
    - Wrap each call in asyncio.wait_for(..., timeout). A call that times out becomes
      Message.tool(error_payload("timeout", <any message>, True), tool_call_id=call.id,
      name=call.name). The other calls still return their normal results.
    - Unknown tools, invalid arguments and ToolError are already handled by execute.
    Hint: asyncio.gather returns results in the order of its arguments.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def tool_loop(
    llm: LLMProvider, tools: Sequence[Tool], messages: Sequence[Message], max_rounds: int
) -> tuple[str, int, str]:
    """Run the model/tool loop and return (final_text, rounds, stopped_reason).

    Each round: call llm.chat(conversation, tools=[t.spec for t in tools]) once.
      - No tool calls in the response: stop with reason "answered".
      - Any call whose (name, arguments) was already requested earlier in this loop, or
        appears twice in the same response: stop with reason "repeated_call" WITHOUT running
        any call of that response.
      - Otherwise append response.to_message(), run every call with common.tools.execute,
        append one tool message per call, and go on.
    After max_rounds model calls without an answer, stop with reason "max_rounds".

    final_text is the content of the LAST model response (it may be ""). rounds is the number
    of llm.chat calls made. Do not modify the `messages` argument.
    Hint: json.dumps(arguments, sort_keys=True) makes equal dicts compare equal as strings.
    """
    raise NotImplementedError("TODO: exercise 3")
