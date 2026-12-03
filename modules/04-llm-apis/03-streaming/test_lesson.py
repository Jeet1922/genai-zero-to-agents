from types import ModuleType

import pytest

from common.llm import FakeLLM


def test_stream_and_time_rejoins_text(lesson):
    m = lesson("main.py")
    text, ttft, total, chunks = m.stream_and_time(
        FakeLLM(["1. Pitch on high ground."]), m.PROMPT, echo=False
    )
    assert text == "1. Pitch on high ground." and chunks == 5 and ttft <= total


def test_main_runs(lesson, capsys):
    lesson("main.py").main(provider=FakeLLM())
    assert "[Step 3]" in capsys.readouterr().out


def test_collect(exercises: ModuleType):
    assert exercises.collect(["Seal ", "", "the ", "seams."]) == ("Seal the seams.", 3)


def test_measure(exercises: ModuleType):
    ticks = iter([10.0, 10.4, 12.0])

    def gen():
        yield ""
        yield "Hello"
        yield " world"

    assert exercises.measure(gen(), lambda: next(ticks)) == {
        "ttft": pytest.approx(0.4),
        "total": pytest.approx(2.0),
        "chunks": 2.0,
    }
    ticks2 = iter([1.0, 1.5])
    assert exercises.measure(iter([]), lambda: next(ticks2)) == {
        "ttft": 0.5,
        "total": 0.5,
        "chunks": 0.0,
    }


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["Refund approved.", "<END>", " ignored"], "Refund approved."),
        (["Refund appr", "oved.<EN", "D> ignored"], "Refund approved."),
        (["no stop here"], "no stop here"),
        (["a<E", "xit"], "a<Exit"),
        (["###", "rest"], ""),
    ],
)
def test_stop_at(exercises: ModuleType, chunks, expected):
    assert "".join(exercises.stop_at(chunks, ["<END>", "###"])) == expected


def test_stop_at_emits_early(exercises: ModuleType):
    out = exercises.stop_at(iter(["Hello there, ", "friend"]), ["<END>"])
    assert next(out).startswith("Hello")  # does not wait for the whole stream
