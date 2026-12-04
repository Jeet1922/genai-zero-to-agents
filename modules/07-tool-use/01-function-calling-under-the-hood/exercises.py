"""07.01 exercises: the prompt-based tool protocol, by hand. Run the checks with:

uv run pytest modules/07-tool-use/01-function-calling-under-the-hood --target=exercises
"""

import inspect
import json
from collections.abc import Callable, Sequence
from typing import Any

from common.llm import LLMProvider, Message, ToolSpec
from common.llm.structured import extract_json  # noqa: F401  (useful for exercise 2)
from common.tools import ToolError  # noqa: F401  (useful for exercise 3)

TOOL_INSTRUCTION = 'To call a tool, reply with only: {"tool": "<name>", "arguments": {...}}'
ANSWER_INSTRUCTION = 'To answer, reply with only: {"answer": "<text>"}'
TOOL_RESULT_TEMPLATE = "Tool result for {name}: {result}"
INVALID_TEMPLATE = "Invalid reply: {reason}. Reply with only one JSON object."


# Exercise 1 (easy)
def tool_prompt(specs: Sequence[ToolSpec]) -> str:
    """Render tool specs as the text block that goes into a system prompt.

    The exact format, lines joined with "\\n":
        You can call these tools:
        <blank line>
        Tool: <name>
        Description: <description>
        Parameters: <json.dumps(parameters, sort_keys=True)>
        <blank line, then the next tool's three lines, in the order given>
        <blank line>
        <TOOL_INSTRUCTION>
        <ANSWER_INSTRUCTION>

    With no specs, return exactly "You have no tools.\\n\\n" + ANSWER_INSTRUCTION.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def parse_tool_request(text: str) -> tuple[Any, ...]:
    """Parse a model reply in the prompt-based protocol.

    Return one of:
        ("tool", name, arguments)   for {"tool": "<name>", "arguments": {...}}
        ("answer", text)            for {"answer": "<text>"}, text stripped of whitespace
        ("invalid", reason)         for anything else; reason is a short non-empty string

    Rules:
      - Pass the text through extract_json first, so ```json fences and chatter are tolerated.
      - Text that is not JSON, or JSON that is not an object, is invalid.
      - "arguments" may be missing (use {}). If it is a string holding a JSON object, decode
        it (some models double-encode). Any other non-object "arguments" is invalid.
      - "tool" must be a non-empty string. "answer" must be a string.
      - An object with BOTH "tool" and "answer", or with neither, is invalid.
    """
    raise NotImplementedError("TODO: exercise 2")


def describe_callables(tools: dict[str, Callable[..., Any]]) -> str:
    """Given (not a TODO): one line per tool, e.g. "- get_product(sku): Look up one product."."""
    lines = []
    for name, func in tools.items():
        params = ", ".join(inspect.signature(func).parameters)
        summary = inspect.cleandoc(func.__doc__ or "").split("\n")[0] or name
        lines.append(f"- {name}({params}): {summary}")
    return "\n".join(lines)


def system_prompt(tools: dict[str, Callable[..., Any]]) -> str:
    """Given (not a TODO): the system prompt for exercise 3."""
    return (
        "You can call these tools:\n"
        f"{describe_callables(tools)}\n\n{TOOL_INSTRUCTION}\n{ANSWER_INSTRUCTION}"
    )


def result_text(result: Any) -> str:
    """Given (not a TODO): strings stay as they are; anything else becomes JSON."""
    return result if isinstance(result, str) else json.dumps(result, default=str)


# Exercise 3 (hard)
def run_manual_tool_loop(
    llm: LLMProvider,
    tools: dict[str, Callable[..., Any]],
    question: str,
    max_turns: int = 3,
) -> tuple[str | None, list[Message]]:
    """Answer `question` with the prompt-based protocol. Return (answer or None, messages).

    1. Start with [Message.system(system_prompt(tools)), Message.user(question)].
    2. Up to `max_turns` times: call llm.chat(messages, temperature=0, json_mode=True),
       append Message.assistant(reply.content), and parse it with parse_tool_request.
       - ("answer", text): return (text, messages).
       - ("tool", name, args): run tools[name](**args) and append
         Message.user(TOOL_RESULT_TEMPLATE.format(name=name, result=result_text(result))).
         Failures do not crash the loop; the result becomes a dict instead:
           unknown name                    -> {"error": "unknown tool '<name>'"}
           ToolError, TypeError, ValueError -> {"error": str(exc)}
       - ("invalid", reason): append Message.user(INVALID_TEMPLATE.format(reason=reason)).
    3. If no answer arrived within max_turns model calls, return (None, messages).
    """
    raise NotImplementedError("TODO: exercise 3")
