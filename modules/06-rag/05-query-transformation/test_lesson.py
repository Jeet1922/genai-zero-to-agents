import re
from types import ModuleType

import pytest

from common.docs import load_golden_qa
from common.llm import FakeLLM, Message


def canned(messages: list[Message]) -> str:
    """Offline stand-in for the model: a fixed reply per prompt type."""
    prompt = messages[-1].content
    if prompt.startswith("Rewrite"):
        return 'Search query: "refund timeline original payment method"'
    if prompt.startswith("Write 3"):
        return (
            "Here are 3 ways to ask:\n"
            "1. When is the refund issued to my original payment method?\n"
            "2) How long does the refund take after inspection?\n"
            "- When is the refund issued to my original payment method?\n"
            '"What is the return processing time?"'
        )
    return (
        "Returns are inspected within 3 business days of arrival. After approval, the refund "
        "is issued to the original payment method within 5 business days."
    )


def test_main_runs_offline(lesson, capsys, fake_embedder):
    llm = FakeLLM(responder=canned)
    lesson("main.py").main(provider=llm, embedder=fake_embedder, limit=5)
    out = capsys.readouterr().out
    for method in ["original", "rewrite", "multi-query (RRF)", "HyDE"]:
        assert method in out
    assert re.search(r"LLM calls in total\s+15\n", out)  # 5 questions x 3 LLM methods
    assert "refund timeline original payment method" in out  # label and quotes removed
    assert "How long does the refund take after inspection?" in out
    assert len(llm.calls) == 15
    assert all(call["temperature"] == 0 for call in llm.calls)
    assert all(call["max_tokens"] for call in llm.calls)  # every call is bounded


def test_select_questions_is_deterministic_and_covers_types(lesson):
    m = lesson("main.py")
    golden = load_golden_qa()
    chosen = m.select_questions(golden, 20)
    assert len(chosen) == 20
    assert chosen == m.select_questions(golden, 20)
    assert {qa.type for qa in chosen} == {"lookup", "table", "multi_doc", "conflict"}
    assert all(qa.type != "unanswerable" for qa in chosen)
    assert {qa.type for qa in m.select_questions(golden, 4)} == {
        "lookup",
        "table",
        "multi_doc",
        "conflict",
    }


def test_clean_query_and_rrf_helpers(lesson):
    m = lesson("main.py")
    assert m.clean_query("Query: 'return window unused items'", "q") == "return window unused items"
    assert m.clean_query("   ", "original question") == "original question"
    fused = m.rrf([["a", "b"], ["b", "c"]])
    assert [i for i, _ in fused] == ["b", "a", "c"]


def test_parse_lines(exercises: ModuleType):
    reply = 'Here you go:\n1. "Refund timing"\n2. refund timing\n- Card refund'
    assert exercises.parse_lines(reply, 5) == ["Refund timing", "Card refund"]
    assert exercises.parse_lines("* one\n• two\n(3) three\n4: four", 10) == [
        "one",
        "two",
        "three",
        "four",
    ]
    assert exercises.parse_lines("a\nb\nc\nd", 2) == ["a", "b"]
    assert exercises.parse_lines("“Curly quotes”\n\n   \n'single'", 5) == ["Curly quotes", "single"]
    assert exercises.parse_lines("Is a 2.5 L pot enough?", 1) == ["Is a 2.5 L pot enough?"]
    assert exercises.parse_lines("", 3) == []


def test_rrf(exercises: ModuleType):
    fused = exercises.rrf([["a", "b", "c"], ["d", "b", "c"]], k=60)
    assert dict(fused)["b"] == pytest.approx(2 / 62)
    assert [i for i, _ in fused] == ["b", "c", "a", "d"]  # a and d tie: id order
    assert dict(exercises.rrf([["x", "x", "y"]], k=1)) == {
        "x": pytest.approx(1 / 2),
        "y": pytest.approx(1 / 4),
    }
    assert exercises.rrf([]) == []


def test_multi_query_search(exercises: ModuleType):
    results = {
        "refund?": ["p1", "p2", "p3"],
        "when is my refund issued": ["p2", "p4", "p1"],
        "refund timeline": ["p2", "p1", "p5"],
    }
    searched: list[tuple[str, int]] = []

    def search(query: str, k: int) -> list[str]:
        searched.append((query, k))
        return results.get(query, [])[:k]

    def generate(question: str) -> list[str]:
        return ["when is my refund issued", "  REFUND?  ", "", "refund timeline"]

    assert exercises.multi_query_search("refund?", generate, search, k=2) == ["p2", "p1"]
    # The original question is searched first; the duplicate and the empty phrasing are not.
    assert [q for q, _ in searched] == ["refund?", "when is my refund issued", "refund timeline"]
    assert all(k == 2 for _, k in searched)

    searched.clear()
    assert exercises.multi_query_search("refund?", lambda q: [], search, k=3) == ["p1", "p2", "p3"]
    assert searched == [("refund?", 3)]
