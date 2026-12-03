import math

import pytest
from pydantic import BaseModel, Field

from common.llm import (
    ChatResponse,
    EmbeddingProvider,
    FakeEmbedder,
    FakeLLM,
    LLMProvider,
    Message,
    StructuredOutputError,
    ToolSpec,
    generate_structured,
)
from common.llm.structured import agenerate_structured, extract_json


class Invoice(BaseModel):
    vendor: str
    total: float = Field(ge=0)


def test_fake_satisfies_protocols() -> None:
    assert isinstance(FakeLLM(), LLMProvider)
    assert isinstance(FakeEmbedder(), EmbeddingProvider)


def test_fake_script_then_echo() -> None:
    llm = FakeLLM(["first", ChatResponse(content="second")])
    msgs = [Message.user("Where is my order?")]
    assert llm.chat(msgs).content == "first"
    assert llm.chat(msgs).content == "second"
    assert llm.chat(msgs).content == "FAKE ANSWER: Where is my order?"
    assert len(llm.calls) == 3


def test_fake_responder_and_usage() -> None:
    llm = FakeLLM(responder=lambda msgs: f"{len(msgs)} messages")
    reply = llm.chat([Message.system("Be brief."), Message.user("Hi")])
    assert reply.content == "2 messages"
    assert reply.usage is not None and reply.usage.input_tokens > 0
    assert reply.model == "fake-model"


def test_fake_records_tools_and_tool_calls() -> None:
    tool = ToolSpec(name="lookup_order", description="Find an order by id")
    llm = FakeLLM([FakeLLM.tool_call("lookup_order", order_id="A-1001")])
    reply = llm.chat([Message.user("Status of A-1001?")], tools=[tool])
    assert reply.tool_calls[0].name == "lookup_order"
    assert reply.tool_calls[0].arguments == {"order_id": "A-1001"}
    assert llm.calls[0]["tools"] == [tool]
    assert reply.to_message().role == "assistant"


def test_fake_stream_rejoins_to_full_text() -> None:
    text = "Refunds are processed within 5 business days."
    chunks = list(FakeLLM([text]).stream([Message.user("x")]))
    assert len(chunks) > 1
    assert "".join(chunks) == text


async def test_fake_async_methods() -> None:
    llm = FakeLLM(["one", "two words"])
    assert (await llm.achat([Message.user("x")])).content == "one"
    assert "".join([c async for c in llm.astream([Message.user("x")])]) == "two words"


def test_fake_embedder_is_normalized_and_word_sensitive() -> None:
    emb = FakeEmbedder(dimension=64)
    a, b, c = emb.embed(["reset my password", "password reset help", "quarterly revenue report"])
    assert math.isclose(sum(x * x for x in a), 1.0)

    def dot(u: list[float], v: list[float]) -> float:
        return sum(x * y for x, y in zip(u, v, strict=True))

    assert dot(a, b) > dot(a, c)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('Sure! ```json\n{"a": 1}\n``` hope that helps', '{"a": 1}'),
        ('Here you go: {"a": {"b": 2}} done', '{"a": {"b": 2}}'),
    ],
)
def test_extract_json(text: str, expected: str) -> None:
    assert extract_json(text) == expected


def test_structured_valid_first_try() -> None:
    llm = FakeLLM(['{"vendor": "Acme Paper", "total": 120.5}'])
    result = generate_structured(llm, [Message.user("Extract the invoice")], Invoice)
    assert result == Invoice(vendor="Acme Paper", total=120.5)
    assert llm.calls[0]["json_mode"] is True


def test_structured_retries_with_error_feedback() -> None:
    llm = FakeLLM(['{"vendor": "Acme Paper", "total": -3}', '{"vendor": "Acme Paper", "total": 3}'])
    result = generate_structured(llm, [Message.user("Extract")], Invoice)
    assert result.total == 3
    retry_conversation = llm.calls[1]["messages"]
    assert isinstance(retry_conversation, list)
    assert "Validation error" in retry_conversation[-1].content


def test_structured_gives_up_after_budget() -> None:
    llm = FakeLLM(["not json"] * 3)
    with pytest.raises(StructuredOutputError) as info:
        generate_structured(llm, [Message.user("Extract")], Invoice, max_retries=2)
    assert info.value.attempts == 3
    assert len(info.value.outputs) == 3


async def test_structured_async() -> None:
    llm = FakeLLM(['{"vendor": "Northshore Freight", "total": 99}'])
    result = await agenerate_structured(llm, [Message.user("Extract")], Invoice)
    assert result.vendor == "Northshore Freight"
