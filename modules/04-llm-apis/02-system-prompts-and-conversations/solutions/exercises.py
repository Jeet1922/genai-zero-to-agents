"""Reference solutions for 04.02."""

from common.llm import Message


def build_messages(system: str, history: list[tuple[str, str]], user: str) -> list[Message]:
    messages = [Message.system(system)]
    for user_text, assistant_text in history:
        messages += [Message.user(user_text), Message.assistant(assistant_text)]
    return [*messages, Message.user(user)]


def keep_last_turns(messages: list[Message], turns: int) -> list[Message]:
    system = [m for m in messages if m.role == "system"]
    rest = [m for m in messages if m.role != "system"]
    if turns <= 0:
        return system
    user_positions = [i for i, m in enumerate(rest) if m.role == "user"]
    start = user_positions[-turns] if len(user_positions) >= turns else 0
    return system + rest[start:]


def normalize_for_strict_providers(messages: list[Message]) -> list[Message]:
    system_text = "\n\n".join(m.content for m in messages if m.role == "system")
    out: list[Message] = [Message.system(system_text)] if system_text else []
    seen_user = False
    for m in messages:
        if m.role == "system":
            continue
        if m.role == "user":
            seen_user = True
        elif not seen_user:
            continue
        if out and out[-1].role == m.role:
            out[-1] = Message(role=m.role, content=f"{out[-1].content}\n\n{m.content}")
        else:
            out.append(Message(role=m.role, content=m.content))
    return out
