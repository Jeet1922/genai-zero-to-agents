"""04.01 exercises: provider adapters. Run the checks with:

uv run pytest modules/04-llm-apis/01-chat-completions --target=exercises
"""

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from common.llm import ChatResponse, Message, ToolSpec, Usage


# Exercise 1 (easy)
def to_ollama_payload(
    messages: Sequence[Message], model: str, temperature: float | None = None
) -> dict[str, Any]:
    """Build the JSON body for POST /api/chat: {"model", "messages": [{"role", "content"}], "stream": False}
    plus "options": {"temperature": t} only when temperature is not None.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def from_ollama_json(body: dict[str, Any], latency_ms: float = 0.0) -> ChatResponse:
    """Turn Ollama's JSON reply into a ChatResponse: content from body["message"]["content"],
    usage from "prompt_eval_count" / "eval_count" (missing counts become 0), model from "model".
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
class CannedProvider:
    """A provider that satisfies the LLMProvider Protocol (see common/llm/base.py) without
    inheriting from anything. It answers every chat with a fixed reply from `answers`, chosen by
    the first keyword (case-insensitive) found in the LAST user message; `default` otherwise.
    It must implement name, model, chat, stream (yield the reply word by word, keeping spaces
    so "".join(...) reproduces it), achat, and astream. Usage: input_tokens = total words in
    all messages, output_tokens = words in the reply.
    """

    name = "canned"

    def __init__(self, answers: dict[str, str], default: str = "Let me check on that.") -> None:
        raise NotImplementedError("TODO: exercise 3")

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        raise NotImplementedError("TODO: exercise 3")

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        raise NotImplementedError("TODO: exercise 3")

    async def achat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        raise NotImplementedError("TODO: exercise 3")

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        raise NotImplementedError("TODO: exercise 3")
        yield ""  # pragma: no cover  (makes this an async generator)


_ = Usage  # you will need Usage in exercise 2
