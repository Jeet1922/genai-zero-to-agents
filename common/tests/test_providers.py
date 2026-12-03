"""Provider translation tests with stand-in SDK clients: no SDK install, no network."""

import json
from types import SimpleNamespace as NS
from typing import Any

import pytest

from common.config import get_settings
from common.errors import SetupError
from common.llm import FakeLLM, LLMProvider, Message, ToolCall, ToolSpec, get_provider
from common.llm.anthropic_provider import AnthropicProvider, to_anthropic_messages
from common.llm.ollama_provider import OllamaProvider, to_ollama_messages
from common.llm.openai_provider import OpenAIProvider, to_openai_messages

SHIPPING_TOOL = ToolSpec(
    name="get_shipping_eta",
    description="Estimated delivery date for an order",
    parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
)
CONVERSATION = [
    Message.system("You are a support agent."),
    Message.user("When does order A-1001 arrive?"),
    Message.assistant(
        "", [ToolCall(id="c1", name="get_shipping_eta", arguments={"order_id": "A-1001"})]
    ),
    Message.tool('{"eta": "2026-12-09"}', tool_call_id="c1", name="get_shipping_eta"),
]


class Recorder:
    """Stands in for an SDK method: records kwargs and returns a canned value."""

    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.result, self.error, self.kwargs = result, error, {}

    def __call__(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.result


# --- Ollama ---------------------------------------------------------------------------
def test_ollama_message_translation() -> None:
    converted = to_ollama_messages(CONVERSATION)
    assert converted[2]["tool_calls"][0]["function"]["arguments"] == {"order_id": "A-1001"}
    assert converted[3] == {
        "role": "tool",
        "content": '{"eta": "2026-12-09"}',
        "tool_name": "get_shipping_eta",
    }


def test_ollama_chat_request_and_response() -> None:
    raw = NS(
        message=NS(
            content="",
            tool_calls=[NS(function=NS(name="get_shipping_eta", arguments={"order_id": "A-1"}))],
        ),
        prompt_eval_count=42,
        eval_count=7,
    )
    chat = Recorder(raw)
    provider = OllamaProvider(model="qwen2.5:3b", client=NS(chat=chat), async_client=object())
    reply = provider.chat(
        CONVERSATION[:2], tools=[SHIPPING_TOOL], temperature=0, max_tokens=50, json_mode=True
    )
    assert chat.kwargs["options"] == {"temperature": 0, "num_predict": 50}
    assert chat.kwargs["format"] == "json"
    assert chat.kwargs["tools"][0]["function"]["name"] == "get_shipping_eta"
    assert reply.tool_calls[0].arguments == {"order_id": "A-1"}
    assert reply.tool_calls[0].id.startswith("call_")
    assert reply.usage is not None and reply.usage.total_tokens == 49


def test_ollama_missing_model_and_server_errors() -> None:
    not_found = Exception("model not found")
    not_found.status_code = 404  # type: ignore[attr-defined]
    provider = OllamaProvider(client=NS(chat=Recorder(error=not_found)), async_client=object())
    with pytest.raises(SetupError, match="ollama pull"):
        provider.chat([Message.user("hi")])

    provider = OllamaProvider(
        client=NS(chat=Recorder(error=ConnectionError("refused"))), async_client=object()
    )
    with pytest.raises(SetupError, match="not reachable"):
        provider.chat([Message.user("hi")])


def test_ollama_stream() -> None:
    parts = [
        NS(message=NS(content="Hel")),
        NS(message=NS(content="lo")),
        NS(message=NS(content="")),
    ]
    provider = OllamaProvider(client=NS(chat=Recorder(iter(parts))), async_client=object())
    assert "".join(provider.stream([Message.user("hi")])) == "Hello"


# --- OpenAI ---------------------------------------------------------------------------
def test_openai_message_translation() -> None:
    converted = to_openai_messages(CONVERSATION)
    call = converted[2]["tool_calls"][0]
    assert call["type"] == "function"
    assert json.loads(call["function"]["arguments"]) == {"order_id": "A-1001"}
    assert converted[3] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": '{"eta": "2026-12-09"}',
    }


def test_openai_chat_response_parsing() -> None:
    raw = NS(
        choices=[
            NS(
                message=NS(
                    content=None,
                    tool_calls=[
                        NS(
                            id="t1",
                            function=NS(name="get_shipping_eta", arguments='{"order_id":"B-7"}'),
                        ),
                        NS(id="t2", function=NS(name="get_shipping_eta", arguments="{broken")),
                    ],
                )
            )
        ],
        usage=NS(prompt_tokens=10, completion_tokens=5),
        model="gpt-test",
    )
    create = Recorder(raw)
    client = NS(chat=NS(completions=NS(create=create)))
    reply = OpenAIProvider(client=client, async_client=object()).chat(
        [Message.user("x")], max_tokens=20, json_mode=True
    )
    assert create.kwargs["max_completion_tokens"] == 20
    assert create.kwargs["response_format"] == {"type": "json_object"}
    assert reply.tool_calls[0].arguments == {"order_id": "B-7"}
    assert reply.tool_calls[1].arguments == {"__raw_arguments__": "{broken"}
    assert reply.content == ""


def test_cloud_providers_require_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    # An empty environment variable wins over any key in a local .env file.
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()
    with pytest.raises(SetupError, match="OPENAI_API_KEY"):
        OpenAIProvider()
    with pytest.raises(SetupError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider()


# --- Anthropic ------------------------------------------------------------------------
def test_anthropic_moves_system_and_merges_tool_results() -> None:
    conversation = [
        *CONVERSATION[:2],
        Message.assistant(
            "Checking both.",
            [
                ToolCall(id="a", name="get_shipping_eta", arguments={"order_id": "A-1"}),
                ToolCall(id="b", name="get_shipping_eta", arguments={"order_id": "A-2"}),
            ],
        ),
        Message.tool("Dec 9", tool_call_id="a"),
        Message.tool("Dec 11", tool_call_id="b"),
    ]
    system, converted = to_anthropic_messages(conversation)
    assert system == "You are a support agent."
    assert [m["role"] for m in converted] == ["user", "assistant", "user"]
    assert converted[1]["content"][0] == {"type": "text", "text": "Checking both."}
    assert [b["tool_use_id"] for b in converted[2]["content"]] == ["a", "b"]


def test_anthropic_chat_response_parsing() -> None:
    raw = NS(
        content=[
            NS(type="text", text="Let me check. "),
            NS(type="tool_use", id="tu1", name="get_shipping_eta", input={"order_id": "C-3"}),
        ],
        usage=NS(input_tokens=30, output_tokens=12),
        model="claude-test",
    )
    create = Recorder(raw)
    provider = AnthropicProvider(client=NS(messages=NS(create=create)), async_client=object())
    reply = provider.chat(CONVERSATION[:2], tools=[SHIPPING_TOOL], json_mode=True)
    assert create.kwargs["max_tokens"] == 1024
    assert "JSON" in create.kwargs["system"]
    assert create.kwargs["tools"][0]["input_schema"] == SHIPPING_TOOL.parameters
    assert reply.content == "Let me check. "
    assert reply.tool_calls[0].id == "tu1"


# --- Factory --------------------------------------------------------------------------
def test_factory_uses_env_setting() -> None:
    provider = get_provider()  # conftest sets GENAI_PROVIDER=fake
    assert isinstance(provider, FakeLLM)
    assert isinstance(provider, LLMProvider)


def test_default_provider_is_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GENAI_PROVIDER")
    get_settings.cache_clear()
    from common.config import Settings

    assert Settings(_env_file=None).provider == "ollama"  # type: ignore[call-arg]


def test_factory_rejects_unknown_provider() -> None:
    with pytest.raises(SetupError, match="Unknown provider"):
        get_provider("mystery")  # type: ignore[arg-type]
