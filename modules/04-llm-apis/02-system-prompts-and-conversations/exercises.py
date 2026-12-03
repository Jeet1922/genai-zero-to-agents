"""04.02 exercises: managing conversation messages. Run the checks with:

uv run pytest modules/04-llm-apis/02-system-prompts-and-conversations --target=exercises
"""

from common.llm import Message


# Exercise 1 (easy)
def build_messages(system: str, history: list[tuple[str, str]], user: str) -> list[Message]:
    """history is a list of (user_text, assistant_text) pairs from earlier turns.
    Return [system, user1, assistant1, user2, assistant2, ..., user] as Message objects.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def keep_last_turns(messages: list[Message], turns: int) -> list[Message]:
    """Keep every system message (in place, at the front) plus the last `turns` user messages
    and everything after each of them. A "turn" starts at a user message.
    turns=0 keeps only the system messages.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def normalize_for_strict_providers(messages: list[Message]) -> list[Message]:
    """Some APIs require one leading system message and strictly alternating user/assistant
    turns that start with a user. Return a new list that:
      - merges all system messages into one leading system message (joined by "\\n\\n")
      - merges consecutive messages of the same role (joined by "\\n\\n")
      - drops any assistant messages that come before the first user message
    Tool messages are out of scope (assume none).
    """
    raise NotImplementedError("TODO: exercise 3")
