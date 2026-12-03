"""Pydantic-validated structured output that works with every provider.

The loop is: ask for JSON matching a schema -> parse -> validate with Pydantic ->
on failure, show the model its own output and the validation error, and ask again.
Treat the model like an unreliable upstream service: validate at the boundary, retry a bounded
number of times, then fail loudly with a typed error.
"""

import json
import re
from collections.abc import Sequence

from pydantic import BaseModel, ValidationError

from common.llm.base import LLMProvider, Message

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class StructuredOutputError(Exception):
    """The model never produced valid output within the retry budget."""

    def __init__(self, schema_name: str, attempts: int, last_error: str, outputs: list[str]):
        super().__init__(
            f"No valid {schema_name} after {attempts} attempt(s). Last error: {last_error}"
        )
        self.attempts = attempts
        self.last_error = last_error
        self.outputs = outputs


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may include code fences or chatter."""
    if match := _FENCE.search(text):
        text = match.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text.strip()


def schema_instruction(schema: type[BaseModel]) -> str:
    return (
        "Reply with one JSON object that validates against this JSON Schema. "
        "Output only the JSON, with no explanation.\n"
        f"{json.dumps(schema.model_json_schema())}"
    )


def _attempt[T: BaseModel](text: str, schema: type[T]) -> tuple[T | None, str]:
    try:
        return schema.model_validate_json(extract_json(text)), ""
    except ValidationError as exc:
        return None, str(exc)


def _retry_messages(output: str, error: str) -> list[Message]:
    return [
        Message.assistant(output),
        Message.user(
            "That reply was not valid. Fix it and reply with only the corrected JSON.\n"
            f"Validation error:\n{error}"
        ),
    ]


def generate_structured[T: BaseModel](
    provider: LLMProvider,
    messages: Sequence[Message],
    schema: type[T],
    *,
    max_retries: int = 2,
    temperature: float | None = 0.0,
) -> T:
    """Return a validated `schema` instance, retrying up to `max_retries` times."""
    conversation = [Message.system(schema_instruction(schema)), *messages]
    outputs: list[str] = []
    error = ""
    for _ in range(max_retries + 1):
        reply = provider.chat(conversation, json_mode=True, temperature=temperature).content
        outputs.append(reply)
        result, error = _attempt(reply, schema)
        if result is not None:
            return result
        conversation += _retry_messages(reply, error)
    raise StructuredOutputError(schema.__name__, len(outputs), error, outputs)


async def agenerate_structured[T: BaseModel](
    provider: LLMProvider,
    messages: Sequence[Message],
    schema: type[T],
    *,
    max_retries: int = 2,
    temperature: float | None = 0.0,
) -> T:
    """Async version of generate_structured."""
    conversation = [Message.system(schema_instruction(schema)), *messages]
    outputs: list[str] = []
    error = ""
    for _ in range(max_retries + 1):
        reply = (
            await provider.achat(conversation, json_mode=True, temperature=temperature)
        ).content
        outputs.append(reply)
        result, error = _attempt(reply, schema)
        if result is not None:
            return result
        conversation += _retry_messages(reply, error)
    raise StructuredOutputError(schema.__name__, len(outputs), error, outputs)
