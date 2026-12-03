"""Reference solutions for 03.05."""

import numpy as np


def block_parameter_count(d: int, ff_mult: int = 4) -> int:
    linear = lambda i, o: i * o + o  # noqa: E731
    return (
        linear(d, 3 * d)
        + linear(d, d)
        + linear(d, ff_mult * d)
        + linear(ff_mult * d, d)
        + 2 * 2 * d
    )


def sinusoidal_positions(n: int, d: int) -> np.ndarray:
    pos = np.arange(n)[:, None]
    freq = 10000.0 ** (-np.arange(0, d, 2) / d)
    pe = np.zeros((n, d))
    pe[:, 0::2] = np.sin(pos * freq)
    pe[:, 1::2] = np.cos(pos * freq)
    return pe


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta
