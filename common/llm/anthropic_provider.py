"""Anthropic provider (optional, paid). Uses the Messages API of the official SDK.

Two differences from the other providers are handled here so lessons never see them:
  * The system prompt is a separate top-level parameter, not a message.
  * Tool calls and tool results are typed content blocks inside assistant/user messages.
"""

import time
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from common.config import get_settings
from common.errors import SetupError, require
from common.llm.base import ChatResponse, Message, ToolCall, ToolSpec, Usage

DEFAULT_MAX_TOKENS = 1024  # The Messages API requires max_tokens on every request.
JSON_INSTRUCTION = "Respond with a single valid JSON object and nothing else."


def to_anthropic_messages(messages: Sequence[Message]) -> tuple[str, list[dict[str, Any]]]:
    """Return (system_prompt, messages) in Anthropic format."""
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            system_parts.append(m.content)
        elif m.role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
            # Results for parallel tool calls must share one user message.
            previous = converted[-1] if converted else None
            if (
                previous is not None
                and previous["role"] == "user"
                and isinstance(previous["content"], list)
                and all(b.get("type") == "tool_result" for b in previous["content"])
            ):
                previous["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
        elif m.role == "assistant" and m.tool_calls:
            blocks: list[dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            blocks.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in m.tool_calls
            )
            converted.append({"role": "assistant", "content": blocks})
        else:
            converted.append({"role": m.role, "content": m.content})
    return "\n\n".join(system_parts), converted


def to_anthropic_tools(tools: Sequence[ToolSpec] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools
    ]


def from_anthropic_response(raw: Any, latency_ms: float) -> ChatResponse:
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    for block in raw.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
    return ChatResponse(
        content="".join(text_parts),
        tool_calls=calls,
        usage=Usage(input_tokens=raw.usage.input_tokens, output_tokens=raw.usage.output_tokens),
        model=raw.model,
        latency_ms=latency_ms,
    )


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        model: str | None = None,
        *,
        client: Any = None,
        async_client: Any = None,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.anthropic_model
        if client is None or async_client is None:
            secret = settings.anthropic_api_key
            key = secret.get_secret_value() if secret else ""
            if not key:
                raise SetupError(
                    problem="GENAI_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.",
                    fix="Add ANTHROPIC_API_KEY to your .env file, or set GENAI_PROVIDER=ollama.",
                )
            anthropic = require("anthropic", "llm")
            client = client or anthropic.Anthropic(api_key=key, timeout=settings.request_timeout_s)
            async_client = async_client or anthropic.AsyncAnthropic(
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
        system, converted = to_anthropic_messages(messages)
        if json_mode:
            # No dedicated JSON flag here: we ask in the system prompt and validate afterwards.
            system = f"{system}\n\n{JSON_INSTRUCTION}".strip()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": converted,
            "max_tokens": max_tokens or DEFAULT_MAX_TOKENS,
        }
        if system:
            kwargs["system"] = system
        if (anthropic_tools := to_anthropic_tools(tools)) is not None:
            kwargs["tools"] = anthropic_tools
        if temperature is not None:
            kwargs["temperature"] = temperature
        return kwargs

    @staticmethod
    def _translate_error(exc: Exception) -> SetupError | None:
        kind = type(exc).__name__
        if kind == "AuthenticationError":
            return SetupError(
                problem="Anthropic rejected the API key.",
                fix="Check ANTHROPIC_API_KEY in your .env file.",
            )
        if kind == "APIConnectionError":
            return SetupError(
                problem="Could not reach the Anthropic API.",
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
            raw = self._client.messages.create(
                **self._kwargs(messages, tools, temperature, max_tokens, json_mode)
            )
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise
        return from_anthropic_response(raw, (time.perf_counter() - start) * 1000)

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        try:
            with self._client.messages.stream(
                **self._kwargs(messages, None, temperature, max_tokens, False)
            ) as events:
                yield from events.text_stream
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
            raw = await self._aclient.messages.create(
                **self._kwargs(messages, tools, temperature, max_tokens, json_mode)
            )
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise
        return from_anthropic_response(raw, (time.perf_counter() - start) * 1000)

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        try:
            async with self._aclient.messages.stream(
                **self._kwargs(messages, None, temperature, max_tokens, False)
            ) as events:
                async for text in events.text_stream:
                    yield text
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise
