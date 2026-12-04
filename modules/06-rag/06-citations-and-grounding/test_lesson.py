import re
from types import ModuleType

import pytest

from common.docs import Passage
from common.llm import FakeLLM, Message

REFUSAL = "I don't know based on the documents."
UNANSWERABLE_HINTS = ("college", "parental", "three-person", "dog")


def fake_model(messages: list[Message]) -> str:
    """Offline stand-in: the naive prompt always answers; the grounded prompts cite source 1,
    add one unsupported sentence and one out-of-range citation, and refuse when they should."""
    system = messages[0].content if messages[0].role == "system" else ""
    user = messages[-1].content
    question = user.rsplit("Question:", 1)[-1].lower()
    if not system:
        return "Yes, we are happy to help with that. It usually takes a few days."
    if any(hint in question for hint in UNANSWERABLE_HINTS):
        return REFUSAL
    match = re.search(r"^\[1\][^\n]*\n(.+)$", user, re.MULTILINE)
    assert match, "sources must be numbered [1].. with a header line"
    # A clean piece of source 1: no quote marks, no sentence break inside.
    sentence = re.split(r"[\"“”]|[.?!]\s", match.group(1))[0].strip().rstrip(".") + "."
    if "Quotes:" in system:
        return (
            f'Quotes:\n"{sentence}" [1]\n"Refunds are instant for everyone." [2]\n'
            f"Answer:\n{sentence} [1]"
        )
    return f"{sentence} [1]\nStudents get a lifetime discount on kayaks [2].\nGifts too [9]."


def test_main_runs_offline(lesson, capsys, fake_embedder):
    llm = FakeLLM(responder=fake_model)
    lesson("main.py").main(provider=llm, embedder=fake_embedder)
    out = capsys.readouterr().out
    assert re.search(r"naive\s+4/4\s+0/6", out)  # naive prompt "answers" all 4 unanswerable
    assert re.search(r"grounded\s+0/4\s+0/6", out)  # grounded prompt refuses exactly those
    assert "possibly unsupported" in out
    assert "no valid citation" in out
    assert "[verbatim]" in out and "[NOT FOUND]" in out
    assert re.search(r"quotes verified verbatim\s+2/4\n", out)
    assert re.search(r"LLM calls in total\s+22\n", out)
    assert len(llm.calls) == 22
    assert all(call["temperature"] == 0 and call["max_tokens"] for call in llm.calls)


def test_check_answer(lesson):
    m = lesson("main.py")
    sources = [
        Passage(
            "returns-policy.md", "Return window", "Unused items can be returned within 60 days."
        ),
        Passage("faq.html", "", "The Repair Center replaces a zipper slider for $18."),
    ]
    answer = (
        "Unused items can be returned within 60 days [1]. "
        "Students get a lifetime discount on kayaks [2]. Gift cards never expire [5]."
    )
    check = m.check_answer(answer, sources)
    assert check.coverage == pytest.approx(2 / 3)
    assert check.invalid == [5]
    assert check.sentences[0].support == 1.0
    assert check.sentences[1].support < 0.5
    assert check.sentences[2].support is None
    assert (check.checked, check.flagged) == (2, 1)
    assert not check.refused


def test_support_and_refusal_helpers(lesson):
    m = lesson("main.py")
    assert m.citations_in("A [1][3] and [2, 4].") == [1, 3, 2, 4]
    assert m.content_words("The refund takes 5 business days") == {
        "refund",
        "take",
        "5",
        "business",
        "day",
    }
    assert m.support_score("A fee of $7.50 is deducted [1].", ["A $7.50 fee is deducted."]) == 1.0
    assert m.support_score("A fee of $9 is deducted [1].", ["A $7.50 fee is deducted."]) == 2 / 3
    assert m.support_score("The [1].", ["anything"]) == 1.0  # no content words to check
    assert m.is_refusal("I don’t know based on the documents.")  # curly apostrophe
    assert m.is_refusal("The context does not mention a student discount.")
    assert not m.is_refusal("Returns are accepted within 60 days [1].")


def test_parse_quote_first_and_format_sources(lesson):
    m = lesson("main.py")
    quotes, answer = m.parse_quote_first(
        'Quotes:\n“Orders of $75 or more ship free.” [1]\n"Second." [2]\nAnswer:\nFree over $75 [1].'
    )
    assert quotes == ["Orders of $75 or more ship free.", "Second."]
    assert answer == "Free over $75 [1]."
    assert m.parse_quote_first("No format at all.") == ([], "No format at all.")
    text = m.format_sources(
        [Passage("returns-policy.md", "Return window", "Sixty days.")],
        {"returns-policy.md": "March 2, 2026"},
    )
    assert text == "[1] returns-policy.md (last updated March 2, 2026)\nReturn window: Sixty days."


def test_split_answer_sentences(exercises: ModuleType):
    split = exercises.split_answer_sentences
    assert split("Returns take 60 days. [1] Pro members get 90. [2]") == [
        "Returns take 60 days. [1]",
        "Pro members get 90. [2]",
    ]
    assert split("The fee is $7.50 [1]. Plus members pay nothing [2][3]!") == [
        "The fee is $7.50 [1].",
        "Plus members pay nothing [2][3]!",
    ]
    assert split("- First point [1]\n- Second point [2]\n\n") == [
        "First point [1]",
        "Second point [2]",
    ]
    assert split("Ships to the U.S. only, e.g. Ohio. Done?") == [
        "Ships to the U.S. only, e.g. Ohio.",
        "Done?",
    ]
    assert split("No. Fuel cannot ship to Hawaii [1].") == [
        "No.",
        "Fuel cannot ship to Hawaii [1].",
    ]
    assert split("  ") == []


def test_citation_report(exercises: ModuleType):
    report = exercises.citation_report(
        "Unused items: 60 days [1]. Pro members: 90 days [2, 5]. Gift cards never expire [7]. Ask us.",
        n_sources=4,
    )
    assert report["coverage"] == pytest.approx(0.5)
    assert report["invalid"] == [5, 7]
    assert report["uncited_sentences"] == ["Gift cards never expire [7].", "Ask us."]
    assert exercises.citation_report("", 4) == {
        "coverage": 0.0,
        "invalid": [],
        "uncited_sentences": [],
    }
    assert exercises.citation_report("Yes [1][1]. [0] No [2].", 2)["invalid"] == [0]


def test_verify_quotes(exercises: ModuleType):
    sources = [
        "Unused items in their original condition can be returned\nwithin 60 days of delivery.",
        "We don't resole shoes.",
    ]
    assert exercises.verify_quotes(
        [
            '"unused items in their original   condition can be returned within 60 days"',
            "We don’t resole shoes.",
            "Unused items can be returned within 90 days.",
            "within 60 days of delivery. We don't resole",  # stitched across two sources
            '""',
        ],
        sources,
    ) == [True, True, False, False, False]
    assert exercises.verify_quotes([], sources) == []
