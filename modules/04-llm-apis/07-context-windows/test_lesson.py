from types import ModuleType

from common.llm import FakeLLM, Message


def test_sliding_window_respects_budget(lesson):
    m = lesson("main.py")
    history = m.long_conversation()
    window = m.sliding_window(history, 300)
    assert m.approx_tokens(window) <= 300
    assert window[0] is m.SYSTEM and window[-1] == history[-1]
    assert "HP-482913" not in " ".join(x.content for x in window)  # turn 1 fell out


def test_summary_strategy_keeps_order_number_when_summary_does(lesson):
    m = lesson("main.py")
    llm = FakeLLM(["Dana asked about gear for order HP-482913."])
    context = m.summarize_then_window(llm, m.long_conversation(), 600)
    assert "HP-482913" in context[1].content


def test_main_runs(lesson, capsys):
    lesson("main.py").main(provider=FakeLLM())
    assert "[Step 3]" in capsys.readouterr().out


def test_estimate_tokens(exercises: ModuleType):
    assert exercises.estimate_tokens([Message.user("abcde"), Message.assistant("")]) == (2 + 4) + (
        0 + 4
    )


def test_fit_to_budget(exercises: ModuleType):
    msgs = [
        Message.system("s"),
        Message.user("u1"),
        Message.assistant("a1"),
        Message.user("u2"),
        Message.assistant("a2"),
        Message.user("q"),
    ]
    count = len  # 1 "token" per message keeps the test readable
    assert [x.content for x in exercises.fit_to_budget(msgs, 4, count)] == ["s", "u2", "a2", "q"]
    assert [x.content for x in exercises.fit_to_budget(msgs, 1, count)] == ["s", "q"]
    assert exercises.fit_to_budget(msgs, 10, count) == msgs


def test_compact(exercises: ModuleType):
    msgs = [
        Message.system("rules"),
        Message.user("I'm Dana, order HP-482913"),
        Message.assistant("Got it"),
        Message.user("hip belt?"),
        Message.assistant("Tighten it."),
        Message.user("and now?"),
    ]
    calls = []

    def summarize(old):
        calls.append(len(old))
        return "Dana asked about her order."

    out = exercises.compact(
        msgs, keep_recent=3, summarize=summarize, pinned=["HP-482913", "Dana", "Summit 45L"]
    )
    assert [m.role for m in out] == ["system", "system", "user", "assistant", "user"]
    assert out[0].content == "rules"
    assert out[1].content == "Earlier conversation: Dana asked about her order.\nPinned: HP-482913"
    assert [m.content for m in out[2:]] == ["hip belt?", "Tighten it.", "and now?"]
    assert calls == [2]
    assert exercises.compact(msgs[:2], keep_recent=5, summarize=summarize, pinned=[]) == msgs[:2]
    assert calls == [2]
