"""Reference solutions for 07.01."""

import inspect
import json
from collections.abc import Callable, Sequence
from typing import Any

from common.llm import LLMProvider, Message, ToolSpec
from common.llm.structured import extract_json
from common.tools import ToolError

TOOL_INSTRUCTION = 'To call a tool, reply with only: {"tool": "<name>", "arguments": {...}}'
ANSWER_INSTRUCTION = 'To answer, reply with only: {"answer": "<text>"}'
TOOL_RESULT_TEMPLATE = "Tool result for {name}: {result}"
INVALID_TEMPLATE = "Invalid reply: {reason}. Reply with only one JSON object."


def tool_prompt(specs: Sequence[ToolSpec]) -> str:
    if not specs:
        return "You have no tools.\n\n" + ANSWER_INSTRUCTION
    lines = ["You can call these tools:"]
    for spec in specs:
        lines += [
            "",
            f"Tool: {spec.name}",
            f"Description: {spec.description}",
            f"Parameters: {json.dumps(spec.parameters, sort_keys=True)}",
        ]
    lines += ["", TOOL_INSTRUCTION, ANSWER_INSTRUCTION]
    return "\n".join(lines)


def parse_tool_request(text: str) -> tuple[Any, ...]:
    try:
        data = json.loads(extract_json(text))
    except json.JSONDecodeError as err:
        return ("invalid", f"not JSON ({err.msg})")
    if not isinstance(data, dict):
        return ("invalid", "not a JSON object")
    has_tool, has_answer = "tool" in data, "answer" in data
    if has_tool and has_answer:
        return ("invalid", "both 'tool' and 'answer' given")
    if has_tool:
        name, args = data["tool"], data.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return ("invalid", "'arguments' is a string that is not JSON")
        if not isinstance(name, str) or not name.strip():
            return ("invalid", "'tool' must be a non-empty string")
        if not isinstance(args, dict):
            return ("invalid", "'arguments' must be a JSON object")
        return ("tool", name, args)
    if has_answer:
        if not isinstance(data["answer"], str):
            return ("invalid", "'answer' must be a string")
        return ("answer", data["answer"].strip())
    return ("invalid", "expected a 'tool' or an 'answer' key")


def describe_callables(tools: dict[str, Callable[..., Any]]) -> str:
    lines = []
    for name, func in tools.items():
        params = ", ".join(inspect.signature(func).parameters)
        summary = inspect.cleandoc(func.__doc__ or "").split("\n")[0] or name
        lines.append(f"- {name}({params}): {summary}")
    return "\n".join(lines)


def system_prompt(tools: dict[str, Callable[..., Any]]) -> str:
    return (
        "You can call these tools:\n"
        f"{describe_callables(tools)}\n\n{TOOL_INSTRUCTION}\n{ANSWER_INSTRUCTION}"
    )


def result_text(result: Any) -> str:
    return result if isinstance(result, str) else json.dumps(result, default=str)


def run_manual_tool_loop(
    llm: LLMProvider,
    tools: dict[str, Callable[..., Any]],
    question: str,
    max_turns: int = 3,
) -> tuple[str | None, list[Message]]:
    messages = [Message.system(system_prompt(tools)), Message.user(question)]
    for _ in range(max_turns):
        reply = llm.chat(messages, temperature=0, json_mode=True)
        messages.append(Message.assistant(reply.content))
        parsed = parse_tool_request(reply.content)
        if parsed[0] == "answer":
            return parsed[1], messages
        if parsed[0] == "tool":
            _, name, args = parsed
            result: Any
            if name not in tools:
                result = {"error": f"unknown tool '{name}'"}
            else:
                try:
                    result = tools[name](**args)
                except (ToolError, TypeError, ValueError) as exc:
                    result = {"error": str(exc)}
            content = TOOL_RESULT_TEMPLATE.format(name=name, result=result_text(result))
        else:
            content = INVALID_TEMPLATE.format(reason=parsed[1])
        messages.append(Message.user(content))
    return None, messages
