"""03.04 exercises: implement attention. Run the checks with:

uv run pytest modules/03-language-models/04-attention-from-scratch --target=exercises
"""

import numpy as np


# Exercise 1 (easy)
def causal_mask(n: int) -> np.ndarray:
    """(n, n) boolean array: True where query i may attend to key j, i.e. j <= i."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return (output, weights) for softmax(q @ k.T / sqrt(d_k)) @ v with q, k (n, d_k) and v (n, d_v).
    Where mask is False, the weight must be exactly 0. Use a numerically stable softmax.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def multi_head_attention(
    x: np.ndarray, w_q: np.ndarray, w_k: np.ndarray, w_v: np.ndarray, w_o: np.ndarray, heads: int
) -> np.ndarray:
    """Multi-head self-attention (no mask) for x of shape (n, d):
    1. project: q = x @ w_q, k = x @ w_k, v = x @ w_v          (each (n, d))
    2. split the last dimension into `heads` chunks of size d // heads
    3. attention per head (use your exercise 2)
    4. concatenate heads back to (n, d) in head order, then multiply by w_o
    Raise ValueError if d is not divisible by heads.
    """
    raise NotImplementedError("TODO: exercise 3")
