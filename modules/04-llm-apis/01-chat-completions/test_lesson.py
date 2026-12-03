from types import ModuleType

from common.llm import FakeLLM, LLMProvider, Message


def test_main_runs_with_fake_provider(lesson, capsys):
    lesson("main.py").main(provider=FakeLLM())
    out = capsys.readouterr().out
    assert "[Step 5]" in out and "skipped" in out


def test_to_ollama_payload(exercises: ModuleType):
    msgs = [Message.system("Be brief."), Message.user("Hi")]
    assert exercises.to_ollama_payload(msgs, "qwen2.5:3b") == {
        "model": "qwen2.5:3b",
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        "stream": False,
    }
    assert exercises.to_ollama_payload(msgs, "m", temperature=0)["options"] == {"temperature": 0}


def test_from_ollama_json(exercises: ModuleType):
    body = {
        "model": "qwen2.5:3b",
        "message": {"role": "assistant", "content": "Offer a replacement pole."},
        "prompt_eval_count": 31,
        "eval_count": 6,
    }
    reply = exercises.from_ollama_json(body, latency_ms=120)
    assert reply.content == "Offer a replacement pole."
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (31, 6)
    assert exercises.from_ollama_json({"message": {"content": "x"}}).usage.total_tokens == 0


async def test_canned_provider(exercises: ModuleType):
    llm = exercises.CannedProvider(
        {"refund": "Refunds take 5 days.", "tracking": "Here is your tracking link."}
    )
    assert isinstance(llm, LLMProvider)
    convo = [
        Message.user("tracking please"),
        Message.assistant("..."),
        Message.user("Where is my REFUND?"),
    ]
    reply = llm.chat(convo)
    assert reply.content == "Refunds take 5 days."
    assert reply.usage.input_tokens == 7 and reply.usage.output_tokens == 4
    assert "".join(llm.stream(convo)) == "Refunds take 5 days."
    assert (await llm.achat([Message.user("hello")])).content == "Let me check on that."
    assert "".join([c async for c in llm.astream(convo)]) == "Refunds take 5 days."
