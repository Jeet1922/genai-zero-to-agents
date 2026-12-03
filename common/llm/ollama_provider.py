"""Ollama provider: talks to a local Ollama server (the course default, free, no key)."""

import time
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from common.config import get_settings
from common.errors import SetupError, require
from common.llm.base import ChatResponse, Message, ToolCall, ToolSpec, Usage

CONNECT_ERRORS = {"ConnectError", "ConnectTimeout"}


def to_ollama_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Translate course messages to the Ollama chat format."""
    converted: list[dict[str, Any]] = []
    for m in messages:
        item: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            item["tool_calls"] = [
                {"function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls
            ]
        if m.role == "tool" and m.name:
            item["tool_name"] = m.name
        converted.append(item)
    return converted


def to_ollama_tools(tools: Sequence[ToolSpec] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


def from_ollama_response(raw: Any, model: str, latency_ms: float) -> ChatResponse:
    """Translate an Ollama chat response into a ChatResponse."""
    message = raw.message
    calls = [
        ToolCall(
            # Ollama does not assign tool-call ids, so we make one up to keep the contract.
            id=f"call_{uuid.uuid4().hex[:8]}",
            name=c.function.name,
            arguments=dict(c.function.arguments or {}),
        )
        for c in (message.tool_calls or [])
    ]
    usage = Usage(
        input_tokens=raw.prompt_eval_count or 0,
        output_tokens=raw.eval_count or 0,
    )
    return ChatResponse(
        content=message.content or "",
        tool_calls=calls,
        usage=usage,
        model=model,
        latency_ms=latency_ms,
    )


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        *,
        client: Any = None,
        async_client: Any = None,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.ollama_model
        self.host = host or settings.ollama_host
        if client is None or async_client is None:
            ollama = require("ollama", "llm")
            client = client or ollama.Client(host=self.host, timeout=settings.request_timeout_s)
            async_client = async_client or ollama.AsyncClient(
                host=self.host, timeout=settings.request_timeout_s
            )
        self._client = client
        self._aclient = async_client

    # -- shared plumbing ----------------------------------------------------------
    def _kwargs(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None,
        temperature: float | None,
        max_tokens: int | None,
        json_mode: bool,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        kwargs: dict[str, Any] = {"model": self.model, "messages": to_ollama_messages(messages)}
        if options:
            kwargs["options"] = options
        ollama_tools = to_ollama_tools(tools)
        if ollama_tools:
            kwargs["tools"] = ollama_tools
        if json_mode:
            kwargs["format"] = "json"
        return kwargs

    def _translate_error(self, exc: Exception) -> SetupError | None:
        status = getattr(exc, "status_code", None)
        if status == 404:
            return SetupError(
                problem=f"The Ollama model '{self.model}' is not downloaded.",
                fix=f"Run: ollama pull {self.model}",
            )
        # Match by name: the ollama SDK may raise errors from whichever HTTP library it bundles.
        if isinstance(exc, ConnectionError) or type(exc).__name__ in CONNECT_ERRORS:
            return SetupError(
                problem=f"Ollama is not reachable at {self.host}.",
                fix="Start it with 'ollama serve' (or open the Ollama app), then 'make doctor'.",
            )
        return None

    # -- LLMProvider --------------------------------------------------------------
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
            raw = self._client.chat(
                **self._kwargs(messages, tools, temperature, max_tokens, json_mode)
            )
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise
        return from_ollama_response(raw, self.model, (time.perf_counter() - start) * 1000)

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        try:
            parts = self._client.chat(
                **self._kwargs(messages, None, temperature, max_tokens, False), stream=True
            )
            for part in parts:
                if part.message.content:
                    yield part.message.content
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
            raw = await self._aclient.chat(
                **self._kwargs(messages, tools, temperature, max_tokens, json_mode)
            )
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise
        return from_ollama_response(raw, self.model, (time.perf_counter() - start) * 1000)

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        try:
            parts = await self._aclient.chat(
                **self._kwargs(messages, None, temperature, max_tokens, False), stream=True
            )
            async for part in parts:
                if part.message.content:
                    yield part.message.content
        except Exception as exc:
            if (err := self._translate_error(exc)) is not None:
                raise err from exc
            raise


class OllamaEmbedder:
    """Embeddings from a local Ollama embedding model (e.g. nomic-embed-text)."""

    name = "ollama-embedder"

    def __init__(self, model: str | None = None, *, client: Any = None) -> None:
        settings = get_settings()
        self.model = model or settings.ollama_embed_model
        if client is None:
            ollama = require("ollama", "llm")
            client = ollama.Client(host=settings.ollama_host)
        self._client = client
        self.dimension = 0  # learned from the first call

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raw = self._client.embed(model=self.model, input=list(texts))
        vectors = [list(map(float, v)) for v in raw.embeddings]
        if vectors:
            self.dimension = len(vectors[0])
        return vectors
