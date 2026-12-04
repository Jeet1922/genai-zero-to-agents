"""07.03 reference solutions."""

import asyncio
import json
from collections.abc import Sequence

from common.llm import ChatResponse, LLMProvider, Message, ToolCall
from common.tools import Tool, execute


# Exercise 1 (easy)
def error_payload(kind: str, message: str, retryable: bool) -> str:
    return json.dumps({"error": kind, "message": message, "retryable": bool(retryable)})


# Exercise 2 (medium)
async def run_calls(
    tools: Sequence[Tool], calls: Sequence[ToolCall], timeout: float
) -> list[Message]:
    async def one(call: ToolCall) -> Message:
        try:
            return await asyncio.wait_for(asyncio.to_thread(execute, tools, call), timeout)
        except TimeoutError:
            content = error_payload(
                "timeout", f"{call.name} did not answer within {timeout:g} s.", True
            )
            return Message.tool(content, tool_call_id=call.id, name=call.name)

    # gather starts every coroutine at once and returns results in argument order.
    return list(await asyncio.gather(*(one(c) for c in calls)))


# Exercise 3 (hard)
def _key(call: ToolCall) -> tuple[str, str]:
    return call.name, json.dumps(call.arguments, sort_keys=True, default=str)


def tool_loop(
    llm: LLMProvider, tools: Sequence[Tool], messages: Sequence[Message], max_rounds: int
) -> tuple[str, int, str]:
    conversation = list(messages)
    specs = [t.spec for t in tools]
    seen: set[tuple[str, str]] = set()
    response = ChatResponse()
    for rounds in range(1, max_rounds + 1):
        response = llm.chat(conversation, tools=specs)
        if not response.tool_calls:
            return response.content, rounds, "answered"
        keys = [_key(c) for c in response.tool_calls]
        if len(set(keys)) < len(keys) or any(k in seen for k in keys):
            return response.content, rounds, "repeated_call"
        seen.update(keys)
        conversation.append(response.to_message())
        conversation.extend(execute(tools, call) for call in response.tool_calls)
    return response.content, max_rounds, "max_rounds"
