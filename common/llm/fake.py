"""Deterministic fakes for tests and CI: no network, no model, no API key.

`FakeLLM` is to an LLM what a test double is to any external service: it satisfies the same
interface (`LLMProvider`) and returns scripted answers, and it records every call so tests can
assert on what the code under test sent.
"""

import hashlib
import math
import re
from collections.abc import AsyncIterator, Callable, Iterator, Sequence

from common.llm.base import ChatResponse, Message, ToolCall, ToolSpec, Usage

Responder = Callable[[list[Message]], ChatResponse | str]
ScriptItem = ChatResponse | str


def _estimate_tokens(text: str) -> int:
    # Rough rule of thumb for English: ~4 characters per token. Good enough for a fake.
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _chunks(text: str) -> list[str]:
    """Split text into word-sized pieces that join back to the original string."""
    return re.findall(r"\S+\s*|\s+", text)


class FakeLLM:
    """A scripted chat model.

    Behaviour, in priority order:
      1. If `responder` is given, it is called with the conversation and its result is returned.
      2. Else, the next item of `script` is returned (a str or a full ChatResponse).
      3. Else (no script, or script used up), it echoes the last user message.
    """

    name = "fake"

    def __init__(
        self,
        script: Sequence[ScriptItem] | None = None,
        *,
        responder: Responder | None = None,
        model: str = "fake-model",
    ) -> None:
        self.model = model
        self._script: list[ScriptItem] = list(script or [])
        self._responder = responder
        self.calls: list[dict[str, object]] = []

    # -- helpers ----------------------------------------------------------------
    @staticmethod
    def tool_call(name: str, call_id: str = "call_1", **arguments: object) -> ChatResponse:
        """Build a scripted response in which the model asks to call one tool."""
        return ChatResponse(tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)])

    def _next(self, messages: list[Message]) -> ChatResponse:
        if self._responder is not None:
            result: ScriptItem = self._responder(messages)
        elif self._script:
            result = self._script.pop(0)
        else:
            last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
            result = f"FAKE ANSWER: {last_user}"
        response = ChatResponse(content=result) if isinstance(result, str) else result
        prompt_text = " ".join(m.content for m in messages)
        response = response.model_copy(
            update={
                "model": self.model,
                "usage": response.usage
                or Usage(
                    input_tokens=_estimate_tokens(prompt_text),
                    output_tokens=_estimate_tokens(response.content),
                ),
            }
        )
        return response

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
        conversation = list(messages)
        self.calls.append(
            {
                "messages": conversation,
                "tools": list(tools or []),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_mode": json_mode,
            }
        )
        return self._next(conversation)

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        response = self.chat(messages, temperature=temperature, max_tokens=max_tokens)
        yield from _chunks(response.content)

    async def achat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse:
        return self.chat(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        for piece in self.stream(messages, temperature=temperature, max_tokens=max_tokens):
            yield piece


class FakeEmbedder:
    """Deterministic embeddings from hashed word counts ("feature hashing").

    Texts that share words get similar vectors, so retrieval tests behave sensibly,
    but there is no notion of meaning: "car" and "automobile" are unrelated here.
    """

    name = "fake-embedder"

    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]
