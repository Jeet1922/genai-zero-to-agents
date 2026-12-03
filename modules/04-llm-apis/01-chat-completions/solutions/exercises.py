"""Reference solutions for 04.01."""

import re
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from common.llm import ChatResponse, Message, ToolSpec, Usage


def to_ollama_payload(
    messages: Sequence[Message], model: str, temperature: float | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
        "stream": False,
    }
    if temperature is not None:
        payload["options"] = {"temperature": temperature}
    return payload


def from_ollama_json(body: dict[str, Any], latency_ms: float = 0.0) -> ChatResponse:
    return ChatResponse(
        content=body["message"]["content"],
        usage=Usage(
            input_tokens=body.get("prompt_eval_count") or 0,
            output_tokens=body.get("eval_count") or 0,
        ),
        model=body.get("model", ""),
        latency_ms=latency_ms,
    )


class CannedProvider:
    name = "canned"

    def __init__(self, answers: dict[str, str], default: str = "Let me check on that.") -> None:
        self.answers = answers
        self.default = default
        self.model = "canned-v1"

    def _reply(self, messages: Sequence[Message]) -> str:
        last = next((m.content.lower() for m in reversed(messages) if m.role == "user"), "")
        return next(
            (answer for key, answer in self.answers.items() if key.lower() in last), self.default
        )

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        reply = self._reply(messages)
        words_in = sum(len(m.content.split()) for m in messages)
        return ChatResponse(
            content=reply,
            usage=Usage(input_tokens=words_in, output_tokens=len(reply.split())),
            model=self.model,
        )

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        yield from re.findall(r"\S+\s*|\s+", self._reply(messages))

    async def achat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        return self.chat(messages)

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        for piece in self.stream(messages):
            yield piece
