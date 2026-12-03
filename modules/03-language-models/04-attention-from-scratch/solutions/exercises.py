"""Reference solutions for 03.04."""

import numpy as np


def causal_mask(n: int) -> np.ndarray:
    return np.tril(np.ones((n, n), dtype=bool))


def scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    scores = q @ k.T / np.sqrt(q.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return weights @ v, weights


def multi_head_attention(
    x: np.ndarray, w_q: np.ndarray, w_k: np.ndarray, w_v: np.ndarray, w_o: np.ndarray, heads: int
) -> np.ndarray:
    d = x.shape[1]
    if d % heads:
        raise ValueError("d must be divisible by heads")
    size = d // heads
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    outputs = [
        scaled_dot_product_attention(
            q[:, h * size : (h + 1) * size],
            k[:, h * size : (h + 1) * size],
            v[:, h * size : (h + 1) * size],
        )[0]
        for h in range(heads)
    ]
    return np.concatenate(outputs, axis=1) @ w_o
