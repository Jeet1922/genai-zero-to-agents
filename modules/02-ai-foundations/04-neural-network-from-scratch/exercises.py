"""02.04 exercises: the building blocks of backpropagation. Run the checks with:

uv run pytest modules/02-ai-foundations/04-neural-network-from-scratch --target=exercises
"""

import numpy as np


# Exercise 1 (easy)
def tanh_and_grad(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (tanh(z), d tanh / dz). Hint: the derivative is 1 - tanh(z)^2."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax for a 2-D array: exp(z_i) / sum_j exp(z_j), each row sums to 1.
    Subtract each row's max first so large logits (e.g. 1000) don't overflow.
    Softmax turns a model's raw scores into probabilities; LLMs apply it over the vocabulary.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def linear_layer_backward(
    x: np.ndarray, w: np.ndarray, grad_out: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For out = x @ w + b with x (n, d_in), w (d_in, d_out), and grad_out = dL/dout (n, d_out),
    return (dL/dx, dL/dw, dL/db). Shapes: (n, d_in), (d_in, d_out), (d_out,).
    Check yourself: every gradient has the same shape as the thing it is the gradient of.
    """
    raise NotImplementedError("TODO: exercise 3")
