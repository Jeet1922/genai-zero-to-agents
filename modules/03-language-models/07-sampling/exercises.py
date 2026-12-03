"""03.07 exercises: implement the decoding knobs. Run the checks with:

uv run pytest modules/03-language-models/07-sampling --target=exercises
"""

import numpy as np


# Exercise 1 (easy)
def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Probabilities softmax(logits / temperature). temperature == 0 means greedy: probability
    1.0 on the argmax (first one if tied), 0 elsewhere. Raise ValueError if temperature < 0.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def nucleus(probs: np.ndarray, p: float) -> np.ndarray:
    """Top-p filtering: keep the smallest set of highest-probability tokens whose sum is >= p,
    zero the rest, renormalize to sum to 1. p must be in (0, 1].
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def sample(
    logits: np.ndarray,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    rng: np.random.Generator,
) -> int:
    """Full sampling pipeline in the order most libraries use: temperature -> top-k -> top-p ->
    draw one index with rng.choice. top_k=None / top_p=None means "don't filter".
    With temperature 0 return the argmax without using rng.
    """
    raise NotImplementedError("TODO: exercise 3")
