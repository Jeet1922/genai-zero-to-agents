"""02.02 exercises: a loss, its gradient, and gradient descent. Run the checks with:

    uv run pytest modules/02-ai-foundations/02-how-machines-learn --target=exercises

All inputs are 1-D NumPy arrays of the same length; the model is pred = w * x + b.
"""

import numpy as np


# Exercise 1 (easy)
def mae(pred: np.ndarray, y: np.ndarray) -> float:
    """Mean absolute error: mean of |pred - y|. Return a Python float."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def mse_gradients(w: float, b: float, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (dLoss/dw, dLoss/db) for L = mean((w*x + b - y)^2).
    Derive it: dL/dw = mean(2 * (pred - y) * x), dL/db = mean(2 * (pred - y)).
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def fit_line(
    x: np.ndarray, y: np.ndarray, lr: float = 0.01, epochs: int = 5000, tol: float = 1e-10
) -> tuple[float, float, int]:
    """Gradient descent from w = b = 0 using mse_gradients. Stop early when the loss improves
    by less than `tol` between two epochs (a loss that goes UP is not convergence). Return (w, b, epochs_run).
    Raise ValueError("diverged") if the loss becomes inf or nan.
    """
    raise NotImplementedError("TODO: exercise 3")
