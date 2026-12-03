from types import ModuleType

from common.llm import FakeLLM, Message


def test_conversation_resends_history(lesson):
    m = lesson("main.py")
    llm = FakeLLM(["Noted.", "Yes, it's covered."])
    convo = m.Conversation("Be helpful.")
    convo.ask(llm, "My order is HP-207604.")
    convo.ask(llm, "Is it covered?")
    sent = llm.calls[1]["messages"]
    assert [msg.role for msg in sent] == ["system", "user", "assistant", "user"]
    assert sent[1].content == "My order is HP-207604."


def test_main_runs(lesson, capsys):
    lesson("main.py").main(provider=FakeLLM())
    assert "[Step 3]" in capsys.readouterr().out


def roles(msgs):
    return [(m.role, m.content) for m in msgs]


def test_build_messages(exercises: ModuleType):
    out = exercises.build_messages("sys", [("u1", "a1"), ("u2", "a2")], "u3")
    assert roles(out) == [
        ("system", "sys"),
        ("user", "u1"),
        ("assistant", "a1"),
        ("user", "u2"),
        ("assistant", "a2"),
        ("user", "u3"),
    ]


def test_keep_last_turns(exercises: ModuleType):
    msgs = [
        Message.system("s"),
        Message.user("u1"),
        Message.assistant("a1"),
        Message.user("u2"),
        Message.assistant("a2"),
        Message.user("u3"),
    ]
    assert roles(exercises.keep_last_turns(msgs, 2)) == [
        ("system", "s"),
        ("user", "u2"),
        ("assistant", "a2"),
        ("user", "u3"),
    ]
    assert roles(exercises.keep_last_turns(msgs, 0)) == [("system", "s")]
    assert len(exercises.keep_last_turns(msgs, 10)) == 6


def test_normalize_for_strict_providers(exercises: ModuleType):
    msgs = [
        Message.assistant("Welcome!"),
        Message.system("Be brief."),
        Message.user("Hi"),
        Message.user("Are you there?"),
        Message.system("Use English."),
        Message.assistant("Yes."),
    ]
    assert roles(exercises.normalize_for_strict_providers(msgs)) == [
        ("system", "Be brief.\n\nUse English."),
        ("user", "Hi\n\nAre you there?"),
        ("assistant", "Yes."),
    ]
