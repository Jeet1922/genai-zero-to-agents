import json
import re

import pytest

from common.llm import ChatResponse, FakeLLM, Message, ToolSpec
from common.tools import ToolError


def fake_model(messages: list[Message]) -> ChatResponse | str:
    """Offline stand-in for both protocols.

    Prompt-based (Step 1): question 1 gets a fenced tool request; question 2 first gets chatter
    (which the parser must reject), then a tool request. Native (Steps 2-3): a real ToolCall for
    the order question and, wrongly, for the tent question; direct answers otherwise.
    """
    system, question, last = messages[0].content, messages[1].content, messages[-1]
    if "Reply with ONLY one JSON object" in system:
        if last.content == question:
            if "HP-621617" in question:
                return '```json\n{"tool": "get_order_status", "arguments": {"order_id": "HP-621617"}}\n```'
            return "Sure! Let me check that for you."
        if last.content.startswith("Your reply was not valid"):
            return '{"tool": "get_product", "arguments": "{\\"sku\\": \\"HP-STOVE-EMB\\"}"}'
        result = json.loads(last.content.split("\n")[1])
        return json.dumps({"answer": f"Looked it up: {result.get('status', result.get('price'))}"})
    if last.role == "tool":
        return f"Here is what I found: {last.content[:40]}"
    if "HP-826452" in question:
        return FakeLLM.tool_call("get_order_status", "call_1", order_id="HP-826452")
    if "tent" in question:
        return FakeLLM.tool_call("get_product", "call_9", sku="HP-TENT-2P")
    return "SKU means stock keeping unit."


def test_main_runs_offline(lesson, capsys):
    llm = FakeLLM(responder=fake_model)
    lesson("main.py").main(provider=llm)
    out = capsys.readouterr().out
    for n in range(1, 5):
        assert f"[Step {n}]" in out
    assert "[our code runs get_order_status" in out and "[our parser rejects it" in out
    assert "Looked it up: shipped" in out  # HP-621617 is shipped in the sample database
    assert "Looked it up: $64.00" in out  # double-encoded arguments were decoded
    assert '"name": "get_order_status"' in out  # Step 2 prints the raw tool_calls
    assert re.search(r"correct abstentions\s+3/4", out)
    assert '"type": "function"' in out
    # 2 + 3 manual calls, 2 native calls, 4 abstention questions
    assert len(llm.calls) == 11
    assert all(c["json_mode"] for c in llm.calls[:5])
    assert all(not c["tools"] for c in llm.calls[:5])
    assert all(len(c["tools"]) == 2 for c in llm.calls[5:])
    # The native loop sent the assistant tool-call message and a linked tool message.
    second_native = llm.calls[6]["messages"]
    assert [m.role for m in second_native] == ["system", "user", "assistant", "tool"]
    assert second_native[3].tool_call_id == "call_1"
    assert json.loads(second_native[3].content)["status"] == "returned"


def test_parse_reply(lesson):
    m = lesson("main.py")
    assert m.parse_reply('{"answer": " Shipped. "}') == ("answer", "Shipped.")
    assert m.parse_reply('Here: {"tool": "get_product", "arguments": {"sku": "HP-TENT-2P"}}') == (
        "tool",
        "get_product",
        {"sku": "HP-TENT-2P"},
    )
    assert m.parse_reply("no json here")[0] == "invalid"
    assert m.parse_reply('{"tool": "get_product", "arguments": [1]}')[0] == "invalid"
    assert m.parse_reply('{"status": "ok"}')[0] == "invalid"


def test_tools_and_run_function(lesson):
    m = lesson("main.py")
    order = m.get_order_status("hp-207604 ")
    assert order["order_id"] == "HP-207604" and "1 x Harbor Rain Shell" in order["items"]
    assert m.get_product("HP-SHELL-HRB")["in_stock"] == 0
    with pytest.raises(ToolError):
        m.get_order_status("HP-000000")
    assert "no order" in json.loads(m.run_function("get_order_status", {"order_id": "X"}))["error"]
    assert "unknown tool" in json.loads(m.run_function("cancel_order", {}))["error"]
    assert (
        "bad arguments" in json.loads(m.run_function("get_product", {"id": "HP-TENT-2P"}))["error"]
    )
    specs = {t.spec.name: t.spec for t in m.NATIVE_TOOLS}
    assert specs["get_product"].parameters["required"] == ["sku"]


SPECS = [
    ToolSpec(
        name="get_order_status",
        description="Look up one order.",
        parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
    ),
    ToolSpec(name="list_stores", description="List store locations."),
]


def test_exercise_1_tool_prompt(exercises):
    text = exercises.tool_prompt(SPECS)
    lines = text.split("\n")
    assert lines[0] == "You can call these tools:" and lines[1] == ""
    assert lines[2:5] == [
        "Tool: get_order_status",
        "Description: Look up one order.",
        'Parameters: {"properties": {"order_id": {"type": "string"}}, "type": "object"}',
    ]
    assert lines[6] == "Tool: list_stores"
    assert lines[-3] == ""
    assert lines[-2:] == [exercises.TOOL_INSTRUCTION, exercises.ANSWER_INSTRUCTION]
    assert len(lines) == 12
    assert exercises.tool_prompt([]) == "You have no tools.\n\n" + exercises.ANSWER_INSTRUCTION


def test_exercise_2_parse_tool_request(exercises):
    parse = exercises.parse_tool_request
    assert parse('{"answer": "  It shipped. "}') == ("answer", "It shipped.")
    assert parse('```json\n{"tool": "get_product", "arguments": {"sku": "HP-TENT-2P"}}\n```') == (
        "tool",
        "get_product",
        {"sku": "HP-TENT-2P"},
    )
    assert parse('{"tool": "list_stores"}') == ("tool", "list_stores", {})
    assert parse('{"tool": "get_product", "arguments": "{\\"sku\\": \\"HP-1\\"}"}') == (
        "tool",
        "get_product",
        {"sku": "HP-1"},
    )
    for bad in [
        "I'll look that up!",
        "[1, 2]",
        '{"tool": "", "arguments": {}}',
        '{"tool": 7}',
        '{"tool": "get_product", "arguments": ["HP-1"]}',
        '{"answer": 42}',
        '{"tool": "get_product", "answer": "done"}',
        '{"result": "ok"}',
    ]:
        kind, *rest = parse(bad)
        assert kind == "invalid", bad
        assert isinstance(rest[0], str) and rest[0], bad


def test_exercise_3_run_manual_tool_loop(exercises):
    seen: list[dict[str, object]] = []

    def get_order_status(order_id: str) -> dict[str, str]:
        """Look up one order."""
        seen.append({"order_id": order_id})
        if order_id == "HP-000000":
            raise ToolError("no such order")
        return {"order_id": order_id, "status": "shipped"}

    tools = {"get_order_status": get_order_status}
    llm = FakeLLM(
        [
            "Let me check.",
            '{"tool": "cancel_order", "arguments": {}}',
            '{"tool": "get_order_status", "arguments": {"order_id": "HP-000000"}}',
            '{"tool": "get_order_status", "arguments": {"wrong": 1}}',
            '{"tool": "get_order_status", "arguments": {"order_id": "HP-621617"}}',
            '{"answer": "Your order has shipped."}',
        ]
    )
    answer, messages = exercises.run_manual_tool_loop(
        llm, tools, "Where is HP-621617?", max_turns=6
    )
    assert answer == "Your order has shipped."
    assert len(llm.calls) == 6 and all(c["json_mode"] for c in llm.calls)
    assert messages[0].role == "system" and "get_order_status(order_id)" in messages[0].content
    assert messages[1] == Message.user("Where is HP-621617?")
    assert [m.role for m in messages[2:]] == ["assistant", "user"] * 5 + ["assistant"]
    assert messages[3].content.startswith("Invalid reply:")
    assert messages[5].content == (
        "Tool result for cancel_order: " + json.dumps({"error": "unknown tool 'cancel_order'"})
    )
    assert messages[7].content == (
        "Tool result for get_order_status: " + json.dumps({"error": "no such order"})
    )
    assert '"error"' in messages[9].content  # TypeError from the wrong argument name
    assert json.loads(messages[11].content.split(": ", 1)[1])["status"] == "shipped"
    assert seen == [{"order_id": "HP-000000"}, {"order_id": "HP-621617"}]

    stuck = FakeLLM(["not json"] * 5)
    answer, messages = exercises.run_manual_tool_loop(stuck, tools, "Hello?", max_turns=2)
    assert answer is None and len(stuck.calls) == 2 and len(messages) == 6
