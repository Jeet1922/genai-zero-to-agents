"""Reference solutions for 02.02."""

import numpy as np


def mae(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - y)))


def mse_gradients(w: float, b: float, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    error = w * x + b - y
    return float(np.mean(2 * error * x)), float(np.mean(2 * error))


def fit_line(
    x: np.ndarray, y: np.ndarray, lr: float = 0.01, epochs: int = 5000, tol: float = 1e-10
) -> tuple[float, float, int]:
    w = b = 0.0
    previous = float("inf")
    for epoch in range(1, epochs + 1):
        dw, db = mse_gradients(w, b, x, y)
        w, b = w - lr * dw, b - lr * db
        loss = float(np.mean((w * x + b - y) ** 2))
        if not np.isfinite(loss):
            raise ValueError("diverged")
        if 0 <= previous - loss < tol:  # a rising loss is not convergence
            return w, b, epoch
        previous = loss
    return w, b, epochs
