"""OpenAI provider (optional, paid). Uses the Chat Completions API of the official SDK."""

import json
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from common.config import get_settings
from common.errors import SetupError, require
from common.llm.base import ChatResponse, Message, ToolCall, ToolSpec, Usage


def to_openai_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            converted.append(
                {"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content}
            )
            continue
        item: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            item["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    # The API carries arguments as a JSON *string*, not an object.
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in m.tool_calls
            ]
        converted.append(item)
    return converted


def to_openai_tools(tools: Sequence[ToolSpec] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        # Keep the broken text so the caller can show it to the model and ask for a fix.
        return {"__raw_arguments__": raw}
    return value if isinstance(value, dict) else {"value": value}


def from_openai_response(raw: Any, latency_ms: float) -> ChatResponse:
    message = raw.choices[0].message
    calls = [
        ToolCall(id=c.id, name=c.function.name, arguments=_parse_arguments(c.function.arguments))
        for c in (message.tool_calls or [])
    ]
    usage = None
    if raw.usage is not None:
        usage = Usage(
            input_tokens=raw.usage.prompt_tokens or 0,
            output_tokens=raw.usage.completion_tokens or 0,
        )
    return ChatResponse(
        content=message.content or "",
        tool_calls=calls,
        usage=usage,
        model=raw.model,
        latency_ms=latency_ms,
    )


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        model: str | None = None,
        *,
        client: Any = None,
        async_client: Any = None,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.openai_model
        if client is None or async_client is None:
            secret = settings.openai_api_key
            key = secret.get_secret_value() if secret else ""
            if not key:
                raise SetupError(
                    problem="GENAI_PROVIDER=openai but OPENAI_API_KEY is not set.",
                    fix="Add OPENAI_API_KEY to your .env file, or set GENAI_PROVIDER=ollama.",
                )
            openai = require("openai", "llm")
            client = client or openai.OpenAI(api_key=key, timeout=settings.request_timeout_s)
            async_client = async_client or openai.AsyncOpenAI(
                api_key=key, timeout=settings.request_timeout_s
            )
        self._client = client
        self._aclient = async_client

    def _kwargs(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None,
        temperature: float | None,
        max_tokens: int | None,
        json_mode: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.model, "messages": to_openai_messages(messages)}
        if (openai_tools := to_openai_tools(tools)) is not None:
            kwargs["tools"] = openai_tools
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_completion_tokens"] = max_tokens
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    @staticmethod
    def _translate_error(exc: Exception) -> SetupError | None:
        kind = type(exc).__name__
        if kind == "AuthenticationError":
            return SetupError(
                problem="OpenAI rejected the API key.",
                fix="Check OPENAI_API_KEY in your .env file.",
            )
        if kind == "APIConnectionError":
            return SetupError(
                problem="Could not reach the OpenAI API.",
                fix="Check your internet connection, or set GENAI_PROVIDER=ollama.",
            )
        return None

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        start = time.perf_counter()
        try:
            raw = self._client.chat.completions.create(
                **self._kwargs(messages, tools, temperature, max_tokens, json_mode)
            )
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise
        return from_openai_response(raw, (time.perf_counter() - start) * 1000)

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        try:
            chunks = self._client.chat.completions.create(
                **self._kwargs(messages, None, temperature, max_tokens, False), stream=True
            )
            for chunk in chunks:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise

    async def achat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        start = time.perf_counter()
        try:
            raw = await self._aclient.chat.completions.create(
                **self._kwargs(messages, tools, temperature, max_tokens, json_mode)
            )
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise
        return from_openai_response(raw, (time.perf_counter() - start) * 1000)

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        try:
            chunks = await self._aclient.chat.completions.create(
                **self._kwargs(messages, None, temperature, max_tokens, False), stream=True
            )
            async for chunk in chunks:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise
