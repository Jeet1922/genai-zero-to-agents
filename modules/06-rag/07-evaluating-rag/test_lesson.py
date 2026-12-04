import json
import re
from types import ModuleType

import pytest

from common.docs import Passage, load_golden_qa
from common.llm import FakeLLM, Message
from common.retrieval import Hit

UNANSWERABLE = {qa.question for qa in load_golden_qa() if qa.type == "unanswerable"}
REFUSAL = "I don't know based on the documents."


def answerer(messages: list[Message]) -> str:
    """Refuses the unanswerable questions; otherwise answers from the first source."""
    user = messages[-1].content
    if any(question in user for question in UNANSWERABLE):
        return REFUSAL
    first_source = user.split("[1]", 1)[1].split("\n\n", 1)[0]
    return f"According to [1], {first_source[:160]}"


def judge(messages: list[Message]) -> str:
    """Route on the JSON Schema that generate_structured puts in the system message."""
    schema = messages[0].content
    if "unsupported_claims" in schema:
        return '{"faithful": true, "unsupported_claims": []}'
    if "winner" in schema:
        return '{"winner": "A", "reason": "It comes first."}'  # maximal position bias
    return '{"verdict": "Correct", "reason": "Matches the reference."}'  # validator lowercases


def test_main_runs_offline(lesson, capsys, tmp_path, fake_embedder):
    llm, grader = FakeLLM(responder=answerer), FakeLLM(responder=judge)
    out_file = tmp_path / "rag_eval.jsonl"
    lesson("main.py").main(
        provider=llm, judge=grader, embedder=fake_embedder, limit=6, output_path=out_file
    )
    out = capsys.readouterr().out

    # 6 questions, round-robin over types: 5 answerable + 1 unanswerable.
    assert len(llm.calls) == 6
    assert all(call["temperature"] == 0.0 for call in llm.calls)
    # 6 correctness + 5 faithfulness (the refusal is skipped) + 2 x 5 pairwise.
    assert len(grader.calls) == 21
    assert re.search(r"total LLM calls\s+27\n", out)
    assert "1/1 unanswerable questions refused" in out
    assert re.search(r"flips \(order changed winner\)\s+5/5", out)
    assert "OVERALL" in out and "Human spot-check" in out

    rows = [json.loads(line) for line in out_file.read_text().splitlines()]
    assert len(rows) == 6
    assert {r["type"] for r in rows} == {"lookup", "table", "multi_doc", "conflict", "unanswerable"}
    unanswerable = next(r for r in rows if r["type"] == "unanswerable")
    assert unanswerable["refused"] and unanswerable["retrieval_hit"] is None
    assert unanswerable["faithful"] is None and unanswerable["failure"] is None
    assert all(r["verdict"] == "correct" for r in rows)


def test_grounded_prompt_numbers_sources(lesson):
    m = lesson("main.py")
    hits = [
        Hit(Passage("returns-policy.md", "Refunds", "Refunds take 5 days.", "r#0"), 0.9),
        Hit(Passage("faq.html", "", "Free shipping over $75.", "f#0"), 0.5),
    ]
    messages = m.grounded_messages("How long do refunds take?", hits)
    assert m.REFUSAL in messages[0].content
    assert "[1] (returns-policy.md › Refunds) Refunds take 5 days." in messages[1].content
    assert "[2] (faq.html › intro)" in messages[1].content
    assert messages[1].content.endswith("Question: How long do refunds take?")


def test_evidence_and_refusal_checks(lesson):
    m = lesson("main.py")
    table_text = "| Tier | Spend |\n| Expedited | 2-3 | $14.95 | $9.95 |"
    hits = [Hit(Passage("shipping.md", "Rates", table_text, "s#0"), 1.0)]
    assert m.evidence_found("| Expedited | 2-3 | $14.95 | $9.95 |", hits)
    assert not m.evidence_found("Orders of $75 or more ship free.", hits)
    assert m.is_refusal("I don’t know based on the documents.")
    assert m.is_refusal("i dont know, based on the documents")
    assert not m.is_refusal("Refunds take 5 days [1].")


def test_categorize_follows_pipeline_order(lesson):
    m = lesson("main.py")

    def record(**kw: object) -> object:
        base = dict(
            id="q",
            type="lookup",
            question="",
            reference="",
            answer="",
            source_docs=[],
            retrieved_ids=[],
            retrieved_docs=[],
            latency_ms=0.0,
            retrieval_hit=True,
            verdict="correct",
            correct=True,
            f1=0.8,
            faithful=True,
        )
        return m.EvalRecord(**{**base, **kw})

    assert m.categorize(record()) is None
    assert m.categorize(
        record(retrieval_hit=False, verdict="incorrect", correct=False, f1=0.1)
    ) == ("retrieval miss")
    assert m.categorize(record(f1=0.2)).startswith("judge disagreement")
    assert m.categorize(record(verdict="incorrect", correct=False, f1=0.1)).startswith(
        "generation error"
    )
    assert m.categorize(record(faithful=False)) == "generation error (unsupported claims)"
    assert m.categorize(record(verdict=None, correct=False)).startswith("judge error")
    assert m.categorize(record(type="unanswerable", refused=False)).startswith("generation error")


def test_normalize_answer(exercises: ModuleType):
    assert (
        exercises.normalize_answer("The refund is issued within 5 business days.")
        == "refund is issued within 5 business days"
    )
    assert exercises.normalize_answer("  A $7.50 fee,   an Exchange!") == "750 fee exchange"
    assert exercises.normalize_answer("Theater, another answer") == "theater another answer"
    assert exercises.normalize_answer("") == ""


def test_token_f1(exercises: ModuleType):
    assert exercises.token_f1("The 60 days.", "60 days") == 1.0
    # pred: [60, days, refund], ref: [60, days]: precision 2/3, recall 1 -> F1 0.8
    assert exercises.token_f1("60 days refund", "60 days") == pytest.approx(0.8)
    # multiplicity: "days days" vs "days": shared 1 -> P 1/2, R 1 -> 2/3
    assert exercises.token_f1("days days", "days") == pytest.approx(2 / 3)
    assert exercises.token_f1("no overlap", "60 days") == 0.0
    assert exercises.token_f1("", "") == 1.0
    assert exercises.token_f1("the", "60 days") == 0.0


def test_summarize(exercises: ModuleType):
    results = [
        {"type": "lookup", "retrieval_hit": True, "correct": True, "faithful": True},
        {"type": "lookup", "retrieval_hit": False, "correct": False, "faithful": False},
        {"type": "unanswerable", "retrieval_hit": None, "correct": True, "faithful": None},
        {"type": "lookup", "retrieval_hit": True, "correct": True, "faithful": None},
    ]
    summary = exercises.summarize(results)
    assert list(summary) == ["lookup", "unanswerable", "overall"]
    assert summary["lookup"] == {
        "n": 3,
        "retrieval_hit_rate": pytest.approx(2 / 3),
        "correct_rate": pytest.approx(2 / 3),
        "faithful_judged": 2,
        "faithful_rate": 0.5,
    }
    assert summary["unanswerable"]["retrieval_hit_rate"] is None
    assert summary["unanswerable"]["faithful_rate"] is None
    assert summary["overall"]["n"] == 4
    assert summary["overall"]["correct_rate"] == 0.75
    assert summary["overall"]["retrieval_hit_rate"] == pytest.approx(2 / 3)
    empty = exercises.summarize([])
    assert empty == {
        "overall": {
            "n": 0,
            "retrieval_hit_rate": None,
            "correct_rate": None,
            "faithful_judged": 0,
            "faithful_rate": None,
        }
    }
