"""03.05 exercises: Transformer components. Run the checks with:

uv run pytest modules/03-language-models/05-transformer-architecture --target=exercises
"""

import numpy as np


# Exercise 1 (easy)
def block_parameter_count(d: int, ff_mult: int = 4) -> int:
    """Parameters in one Transformer block as built in main.py (all Linear layers have biases):
    qkv Linear(d, 3d) + proj Linear(d, d) + mlp Linear(d, ff_mult*d) and Linear(ff_mult*d, d)
    + two LayerNorms (each has d weights and d biases).
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def sinusoidal_positions(n: int, d: int) -> np.ndarray:
    """(n, d) positional encodings: PE[p, 2i] = sin(p / 10000**(2i/d)), PE[p, 2i+1] = cos(same).
    d is even.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Layer normalization over the LAST axis: (x - mean) / sqrt(var + eps) * gamma + beta,
    with the (biased) variance of each row. Must match torch.nn.LayerNorm.
    """
    raise NotImplementedError("TODO: exercise 3")
