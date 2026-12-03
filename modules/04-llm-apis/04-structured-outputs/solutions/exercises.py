"""Reference solutions for 04.04."""

from pydantic import BaseModel, ValidationError

from common.llm import LLMProvider, Message


def find_json_object(text: str) -> str | None:
    depth, start, in_string, escaped = 0, -1, False, False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"' and depth > 0:
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def validate_reply(text: str, model: type[BaseModel]) -> tuple[BaseModel | None, str]:
    candidate = find_json_object(text)
    if candidate is None:
        return None, "No JSON object found in the reply."
    try:
        return model.model_validate_json(candidate), ""
    except ValidationError as err:
        details = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in err.errors()
        )
        return None, details


def structured_call(
    llm: LLMProvider, messages: list[Message], model: type[BaseModel], max_retries: int = 2
) -> tuple[BaseModel, int]:
    conversation = list(messages)
    error = ""
    for attempt in range(1, max_retries + 2):
        reply = llm.chat(conversation, json_mode=True, temperature=0).content
        result, error = validate_reply(reply, model)
        if result is not None:
            return result, attempt
        conversation += [
            Message.assistant(reply),
            Message.user(f"Invalid reply. Fix these problems and return only JSON: {error}"),
        ]
    raise ValueError(error)
