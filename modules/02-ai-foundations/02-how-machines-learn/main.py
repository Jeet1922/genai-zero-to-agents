"""02.02: How machines learn: features, labels, loss, gradient descent, training vs. inference.

Learns shipping cost from package weight (and then weight plus distance) with nothing but
NumPy: define a model, measure its error with a loss function, compute the gradient, and step
downhill. Prints the loss as training progresses, shows what a bad learning rate does, and
separates the expensive training phase from cheap inference.

Run it with:
    uv run python modules/02-ai-foundations/02-how-machines-learn/main.py
"""

from common import exit_missing, run_main
from common.utils import banner, show, step, table

try:
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "ml")

TRUE_BASE, TRUE_PER_KG, TRUE_PER_100KM = 4.50, 1.80, 0.90


def make_shipments(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic but realistic data. Features: [weight_kg, distance_100km]. Label: cost in USD."""
    rng = np.random.default_rng(seed)
    weight = rng.uniform(0.2, 20.0, n)
    distance = rng.uniform(0.5, 30.0, n)  # hundreds of km
    noise = rng.normal(0, 1.5, n)  # real prices are never exact
    cost = TRUE_BASE + TRUE_PER_KG * weight + TRUE_PER_100KM * distance + noise
    return np.column_stack([weight, distance]), cost


def mse(pred: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error: the average of (prediction - truth)^2."""
    return float(np.mean((pred - y) ** 2))


def train(
    x: np.ndarray, y: np.ndarray, lr: float, epochs: int, log_every: int = 0
) -> tuple[np.ndarray, float, list[tuple[int, float]]]:
    """Batch gradient descent for y ≈ x @ w + b. Returns weights, bias, and the loss history."""
    n, d = x.shape
    w, b = np.zeros(d), 0.0
    history = []
    for epoch in range(epochs + 1):
        pred = x @ w + b  # forward pass: the model's current guesses
        error = pred - y
        with np.errstate(over="ignore", invalid="ignore"):  # a diverging run overflows to inf
            loss = float(np.mean(error**2))
        if log_every and epoch % log_every == 0:
            history.append((epoch, loss))
        if not np.isfinite(loss):
            history.append((epoch, loss))
            break
        # Gradient of MSE: d/dw = 2/n * x^T (pred - y);  d/db = 2/n * sum(pred - y)
        grad_w = 2 / n * (x.T @ error)
        grad_b = 2 / n * float(error.sum())
        w -= lr * grad_w  # step downhill
        b -= lr * grad_b
    return w, b, history


def main() -> None:
    banner("02.02 How machines learn")

    step(1, "Data: features (inputs) and labels (answers)")
    x, y = make_shipments()
    show("examples", len(y))
    table(
        ["weight_kg", "distance_100km", "cost_usd (label)"],
        [[f"{a:.1f}", f"{b:.1f}", f"{c:.2f}"] for (a, b), c in zip(x[:4], y[:4], strict=True)],
    )

    step(2, "A model with one feature: cost = w * weight + b")
    weight_only = x[:, :1]
    w, b, history = train(weight_only, y, lr=0.002, epochs=10000, log_every=2000)
    table(["epoch", "loss (MSE)"], [[e, f"{loss:,.2f}"] for e, loss in history])
    show("learned w (per kg)", f"{w[0]:.3f}   (true value {TRUE_PER_KG})")
    show("learned b (base)", f"{b:.3f}")
    show("why b is off", "distance is missing, so the model hides its effect in b")

    step(3, "Add a second feature: cost = w1 * weight + w2 * distance + b")
    w, b, history = train(x, y, lr=0.002, epochs=20000, log_every=5000)
    table(["epoch", "loss (MSE)"], [[e, f"{loss:,.2f}"] for e, loss in history])
    show("learned w1, w2, b", f"{w[0]:.2f}, {w[1]:.2f}, {b:.2f}")
    show("true values", f"{TRUE_PER_KG}, {TRUE_PER_100KM}, {TRUE_BASE}")
    show("final loss vs. noise", f"{history[-1][1]:.2f} vs. noise variance {1.5**2:.2f}")

    step(4, "The learning rate decides whether training works")
    rows = []
    for lr in (0.0002, 0.002, 0.009):
        _, _, hist = train(x, y, lr=lr, epochs=300, log_every=300)
        final = hist[-1][1]
        rows.append([lr, f"{final:,.2f}" if np.isfinite(final) else "diverged (inf/nan)"])
    table(["learning rate", "loss after 300 epochs"], rows)

    step(5, "Training vs. inference")
    print("  Training: 20,000 passes over the data to find w and b (done once).")
    print("  Inference: one multiply-add per prediction (done per request).")
    package = np.array([[7.5, 12.0]])  # 7.5 kg, 1,200 km
    show("quote for 7.5 kg, 1,200 km", f"${float((package @ w + b)[0]):.2f}")


if __name__ == "__main__":
    run_main(main)
