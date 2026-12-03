"""02.05: The same network in PyTorch, and why frameworks exist.

Rebuilds the 02.04 network (30 -> 16 ReLU -> 1) with torch.nn, shows that autograd computes the
same gradients we derived by hand, then trains it the way real projects do: mini-batches from
a DataLoader, an optimizer (Adam), and separate train/eval modes. Runs on CPU; uses a GPU or
Apple MPS automatically if one is available.

Run it with:
    uv run python modules/02-ai-foundations/05-pytorch-network/main.py
"""

import time

from common import exit_missing, run_main
from common.utils import banner, show, step, table

try:
    import numpy as np
    import torch
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:
    exit_missing(exc, "ml")

SEED = 0


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_model(n_in: int = 30, n_hidden: int = 16) -> nn.Module:
    # The network outputs a raw score (logit). BCEWithLogitsLoss applies the sigmoid inside,
    # which is more numerically stable than sigmoid followed by BCELoss.
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Linear(n_hidden, 1))


def load_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    data = load_breast_cancer()
    x_tr, x_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target
    )
    mean, std = x_tr.mean(axis=0), x_tr.std(axis=0)
    as_t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return as_t((x_tr - mean) / std), as_t((x_te - mean) / std), as_t(y_tr), as_t(y_te)


def manual_gradients(
    w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, x: np.ndarray, y: np.ndarray
) -> dict[str, np.ndarray]:
    """The 02.04 backprop, condensed (weights stored as (in, out) here)."""
    z1 = x @ w1 + b1
    h = np.maximum(0, z1)
    p = 1 / (1 + np.exp(-(h @ w2 + b2).ravel()))
    dz2 = (p - y).reshape(-1, 1) / len(y)
    dz1 = (dz2 @ w2.T) * (z1 > 0)
    return {"w1": x.T @ dz1, "b1": dz1.sum(0), "w2": h.T @ dz2, "b2": dz2.sum(0)}


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()  # switches off training-only behavior such as dropout
    with torch.no_grad():  # no gradient bookkeeping needed for inference
        return float(((model(x).squeeze(1) > 0).float() == y).float().mean())


def main() -> None:
    banner("02.05 The same network in PyTorch")
    torch.manual_seed(SEED)
    show("torch version", torch.__version__)
    device = pick_device()
    show("device", device)

    step(1, "Tensors and autograd")
    w = torch.tensor([0.5, -0.3, 0.9], requires_grad=True)
    x = torch.tensor([0.8, -1.2, 2.0])
    z = torch.sigmoid(x @ w - 0.4)
    z.backward()  # autograd walks the recorded operations backwards (backprop)
    show("sigmoid(x . w + b)", f"{z.item():.3f}")
    show("dz/dw from autograd", [round(v, 4) for v in w.grad.tolist()])
    show("check: z(1-z) * x", [round(v, 4) for v in (z * (1 - z) * x).detach().tolist()])

    step(2, "Autograd vs. our hand-written backprop from 02.04")
    x_tr, x_te, y_tr, y_te = load_tensors()
    model = make_model()
    loss_fn = nn.BCEWithLogitsLoss()
    loss = loss_fn(model(x_tr[:32]).squeeze(1), y_tr[:32])
    loss.backward()
    lin1, lin2 = model[0], model[2]
    manual = manual_gradients(
        lin1.weight.detach().numpy().T,
        lin1.bias.detach().numpy(),
        lin2.weight.detach().numpy().T,
        lin2.bias.detach().numpy(),
        x_tr[:32].numpy().astype(np.float64),
        y_tr[:32].numpy().astype(np.float64),
    )
    auto = {
        "w1": lin1.weight.grad.numpy().T,
        "b1": lin1.bias.grad.numpy(),
        "w2": lin2.weight.grad.numpy().T,
        "b2": lin2.bias.grad.numpy(),
    }
    table(
        ["parameter", "shape", "max |autograd - manual|"],
        [[k, tuple(auto[k].shape), f"{np.abs(auto[k] - manual[k]).max():.1e}"] for k in auto],
    )

    step(3, "Train with mini-batches and Adam")
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)
    start = time.perf_counter()
    rows = []
    for epoch in range(1, 31):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()  # gradients accumulate by default; clear them each step
            batch_loss = loss_fn(model(xb).squeeze(1), yb)
            batch_loss.backward()
            optimizer.step()
            total += batch_loss.item() * len(yb)
        if epoch in (1, 5, 10, 20, 30):
            rows.append(
                [
                    epoch,
                    f"{total / len(y_tr):.4f}",
                    f"{accuracy(model, x_te.to(device), y_te.to(device)):.3f}",
                ]
            )
    table(["epoch", "train loss", "test accuracy"], rows)
    show(
        "training time",
        f"{time.perf_counter() - start:.2f} s for 30 epochs ({len(loader)} batches each)",
    )

    step(4, "Save and reload the trained weights")
    state = model.state_dict()
    show("state_dict keys", list(state))
    clone = make_model().to(device)
    clone.load_state_dict(state)
    show("reloaded accuracy", f"{accuracy(clone, x_te.to(device), y_te.to(device)):.3f}")
    show("trainable parameters", sum(p.numel() for p in model.parameters() if p.requires_grad))


if __name__ == "__main__":
    run_main(main)
