"""Reference solutions for 03.06."""

from collections.abc import Callable


def chatml(messages: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def top_k_tokens(probs: dict[str, float], k: int) -> list[tuple[str, float]]:
    return sorted(probs.items(), key=lambda item: (-item[1], item[0]))[:k]


def greedy_decode(
    next_probs: Callable[[list[str]], dict[str, float]],
    prompt: list[str],
    max_new: int,
    stop: str = "<eos>",
) -> list[str]:
    tokens = list(prompt)
    new: list[str] = []
    for _ in range(max_new):
        token = top_k_tokens(next_probs(tokens), 1)[0][0]
        tokens.append(token)
        new.append(token)
        if token == stop:
            break
    return new
