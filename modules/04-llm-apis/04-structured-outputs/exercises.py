"""04.04 exercises: validated structured output, by hand. Run the checks with:

uv run pytest modules/04-llm-apis/04-structured-outputs --target=exercises
"""

from pydantic import BaseModel

from common.llm import LLMProvider, Message


# Exercise 1 (easy)
def find_json_object(text: str) -> str | None:
    """Return the first complete top-level JSON object in text ("{...}" with balanced braces),
    ignoring braces inside JSON strings. None if there isn't one.
    find_json_object('Sure! {"a": {"b": "}"}} hope that helps') == '{"a": {"b": "}"}}'
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def validate_reply(text: str, model: type[BaseModel]) -> tuple[BaseModel | None, str]:
    """(instance, "") on success; (None, error_message) if no JSON object is found or Pydantic
    rejects it. The error message must name every failing field (use ValidationError.errors()).
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def structured_call(
    llm: LLMProvider, messages: list[Message], model: type[BaseModel], max_retries: int = 2
) -> tuple[BaseModel, int]:
    """Call llm.chat(..., json_mode=True, temperature=0) and validate the reply. On failure,
    append the bad reply as an assistant message and a user message containing the error, and
    try again, up to max_retries extra calls. Return (instance, calls_made).
    Raise ValueError with the last error if every attempt fails.
    """
    raise NotImplementedError("TODO: exercise 3")
