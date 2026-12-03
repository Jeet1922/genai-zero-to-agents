"""03.06 exercises: what happens inside text generation. Run the checks with:

uv run pytest modules/03-language-models/06-running-a-local-model --target=exercises
"""

from collections.abc import Callable


# Exercise 1 (easy)
def chatml(messages: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
    """Format messages in the ChatML template that SmolLM2 and many open models use:

        <|im_start|>system
        You are helpful.<|im_end|>
        <|im_start|>user
        Hi<|im_end|>
        <|im_start|>assistant

    Each message is "<|im_start|>{role}\\n{content}<|im_end|>\\n". With add_generation_prompt,
    append "<|im_start|>assistant\\n" so the model writes the assistant's turn.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def top_k_tokens(probs: dict[str, float], k: int) -> list[tuple[str, float]]:
    """The k most probable tokens, highest first, ties broken alphabetically."""
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def greedy_decode(
    next_probs: Callable[[list[str]], dict[str, float]],
    prompt: list[str],
    max_new: int,
    stop: str = "<eos>",
) -> list[str]:
    """Greedy generation with any model: repeatedly call next_probs(tokens so far), append the
    most probable token (ties: alphabetical), stop after `max_new` new tokens or right after
    appending `stop`. Return only the NEW tokens (including `stop` if produced).
    """
    raise NotImplementedError("TODO: exercise 3")
