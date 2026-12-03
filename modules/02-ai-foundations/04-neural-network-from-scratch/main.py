"""02.04: A neuron and a tiny neural network from scratch in NumPy.

Builds one neuron (weighted sum + activation), then a two-layer network (30 inputs -> 16 ReLU
units -> 1 sigmoid output) for the breast-cancer dataset. Implements the forward pass, the
binary cross-entropy loss, backpropagation by hand, checks the hand-derived gradients against
numerical ones, and trains with gradient descent.

Run it with:
    uv run python modules/02-ai-foundations/04-neural-network-from-scratch/main.py
"""

from dataclasses import dataclass

from common import exit_missing, run_main
from common.utils import banner, show, step, table

try:
    import numpy as np
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
except ImportError as exc:
    exit_missing(exc, "ml")

SEED = 0


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0, z)


def bce(p: np.ndarray, y: np.ndarray) -> float:
    """Binary cross-entropy: -mean(y log p + (1-y) log(1-p)). Punishes confident wrong answers."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class TwoLayerNet:
    w1: np.ndarray  # (inputs, hidden)
    b1: np.ndarray  # (hidden,)
    w2: np.ndarray  # (hidden, 1)
    b2: np.ndarray  # (1,)

    @classmethod
    def create(cls, n_in: int, n_hidden: int, seed: int = SEED) -> "TwoLayerNet":
        rng = np.random.default_rng(seed)
        # He initialization: scale by sqrt(2 / fan_in) so ReLU activations keep a stable size.
        return cls(
            w1=rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
            b1=np.zeros(n_hidden),
            w2=rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, 1)),
            b2=np.zeros(1),
        )

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = x @ self.w1 + self.b1  # (n, hidden): weighted sums of the hidden layer
        h = relu(z1)  # hidden activations
        z2 = h @ self.w2 + self.b2  # (n, 1)
        p = sigmoid(z2).ravel()  # probability of class 1 (benign)
        return p, {"x": x, "z1": z1, "h": h}

    def backward(
        self, y: np.ndarray, p: np.ndarray, cache: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Backpropagation: apply the chain rule from the loss back to every parameter."""
        n = len(y)
        dz2 = (p - y).reshape(-1, 1) / n  # dLoss/dz2 for sigmoid + BCE simplifies to (p - y)/n
        grads = {"w2": cache["h"].T @ dz2, "b2": dz2.sum(axis=0)}
        dh = dz2 @ self.w2.T  # pass the error back through w2
        dz1 = dh * (cache["z1"] > 0)  # ReLU passes gradient only where it was active
        grads["w1"] = cache["x"].T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        return grads

    def step(self, grads: dict[str, np.ndarray], lr: float) -> None:
        for name, grad in grads.items():
            setattr(self, name, getattr(self, name) - lr * grad)

    def n_params(self) -> int:
        return sum(a.size for a in (self.w1, self.b1, self.w2, self.b2))


def numerical_grad(
    net: TwoLayerNet,
    x: np.ndarray,
    y: np.ndarray,
    name: str,
    index: tuple[int, ...],
    eps: float = 1e-5,
) -> float:
    """Central difference: (L(theta + eps) - L(theta - eps)) / 2 eps, for one parameter."""
    param = getattr(net, name)
    original = param[index]
    param[index] = original + eps
    up = bce(net.forward(x)[0], y)
    param[index] = original - eps
    down = bce(net.forward(x)[0], y)
    param[index] = original
    return (up - down) / (2 * eps)


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = load_breast_cancer()
    x_tr, x_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target
    )
    mean, std = x_tr.mean(axis=0), x_tr.std(axis=0)  # statistics from training data only
    return (x_tr - mean) / std, (x_te - mean) / std, y_tr.astype(float), y_te.astype(float)


def train(
    net: TwoLayerNet, x: np.ndarray, y: np.ndarray, lr: float, epochs: int
) -> list[tuple[int, float]]:
    history = []
    for epoch in range(epochs + 1):
        p, cache = net.forward(x)
        if epoch % (epochs // 5) == 0:
            history.append((epoch, bce(p, y)))
        net.step(net.backward(y, p, cache), lr)
    return history


def main() -> None:
    banner("02.04 A neural network from scratch in NumPy")

    step(1, "One neuron: weighted sum, then an activation")
    x = np.array([0.8, -1.2, 2.0])  # three standardized measurements
    w, b = np.array([0.5, -0.3, 0.9]), -0.4
    z = float(x @ w + b)
    show("z = x . w + b", f"{z:.3f}")
    show("sigmoid(z) = probability", f"{float(sigmoid(np.array(z))):.3f}")
    show("relu(z)", f"{float(relu(np.array(z))):.3f}")

    step(2, "Data: 569 tumors, 30 measurements each")
    x_tr, x_te, y_tr, y_te = load_data()
    show("train / test", f"{len(y_tr)} / {len(y_te)}")
    net = TwoLayerNet.create(n_in=30, n_hidden=16)
    show("network", "30 inputs -> 16 ReLU -> 1 sigmoid")
    show("parameters", net.n_params())
    p, _ = net.forward(x_tr)
    show("loss before training", f"{bce(p, y_tr):.3f} (random guessing is ln 2 = 0.693)")

    step(3, "Gradient check: hand-derived backprop vs. numerical estimate")
    p, cache = net.forward(x_tr[:32])
    grads = net.backward(y_tr[:32], p, cache)
    rows = []
    for name, index in [("w1", (0, 0)), ("w1", (7, 3)), ("b1", (5,)), ("w2", (2, 0)), ("b2", (0,))]:
        analytic = float(grads[name][index])
        numeric = numerical_grad(net, x_tr[:32], y_tr[:32], name, index)
        rows.append(
            [
                f"{name}{list(index)}",
                f"{analytic:+.6f}",
                f"{numeric:+.6f}",
                f"{abs(analytic - numeric):.1e}",
            ]
        )
    table(["parameter", "backprop", "numerical", "difference"], rows)

    step(4, "Train with gradient descent")
    history = train(net, x_tr, y_tr, lr=0.5, epochs=500)
    table(["epoch", "training loss"], [[e, f"{loss:.4f}"] for e, loss in history])

    step(5, "Evaluate on data the network never saw")
    p_test, _ = net.forward(x_te)
    accuracy = float(((p_test >= 0.5) == y_te).mean())
    show("test accuracy", f"{accuracy:.3f}")
    show("test loss", f"{bce(p_test, y_te):.4f}")
    confident_wrong = int((np.abs(p_test - y_te) > 0.9).sum())
    show("confidently wrong (>90%)", confident_wrong)


if __name__ == "__main__":
    run_main(main)
