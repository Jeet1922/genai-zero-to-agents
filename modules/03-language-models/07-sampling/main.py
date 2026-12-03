"""03.07: Sampling: temperature, top-k, top-p, and why LLM outputs are non-deterministic.

Takes one realistic next-token distribution (the word after "Your order has been") and shows
exactly how temperature reshapes it, how top-k and top-p (nucleus) cut off unlikely tokens,
and what 1,000 samples under each setting look like. Ends with the determinism checklist.

Run it with:
    uv run python modules/03-language-models/07-sampling/main.py
"""

from common import exit_missing, run_main
from common.utils import banner, show, step, table

try:
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "nlp")

VOCAB = [
    "shipped",
    "delivered",
    "cancelled",
    "refunded",
    "delayed",
    "updated",
    "lost",
    "eaten",
    "launched",
]
LOGITS = np.array([3.1, 2.9, 1.8, 1.5, 1.2, 0.9, 0.3, -1.0, -2.0])  # raw model scores


def softmax_t(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature divides the logits before softmax: <1 sharpens, >1 flattens."""
    z = logits / max(temperature, 1e-6)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def top_k(probs: np.ndarray, k: int) -> np.ndarray:
    keep = np.argsort(probs)[::-1][:k]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()


def top_p(probs: np.ndarray, p: float) -> np.ndarray:
    """Keep the smallest set of most-likely tokens whose total probability reaches p."""
    order = np.argsort(probs)[::-1]
    cumulative = np.cumsum(probs[order])
    cutoff = int(np.searchsorted(cumulative, p) + 1)  # include the token that crosses p
    out = np.zeros_like(probs)
    out[order[:cutoff]] = probs[order[:cutoff]]
    return out / out.sum()


def sample_counts(probs: np.ndarray, n: int, seed: int) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(VOCAB), size=n, p=probs)
    return {
        VOCAB[i]: int((draws == i).sum()) for i in np.argsort(probs)[::-1] if (draws == i).any()
    }


def fmt(probs: np.ndarray) -> list[str]:
    return [f"{p:.2f}" if p > 0 else "-" for p in probs]


def main() -> None:
    banner("03.07 Sampling")

    step(1, "The model's scores (logits) for the word after 'Your order has been'")
    table(
        ["token", "logit", "P (temperature 1)"],
        [
            [t, f"{lg:+.1f}", f"{p:.3f}"]
            for t, lg, p in zip(VOCAB, LOGITS, softmax_t(LOGITS, 1.0), strict=True)
        ],
    )

    step(2, "Temperature reshapes the distribution")
    temps = [0.2, 0.7, 1.0, 1.5]
    dists = {t: softmax_t(LOGITS, t) for t in temps}
    table(
        ["token", *[f"T={t}" for t in temps]],
        [[tok, *[f"{dists[t][i]:.2f}" for t in temps]] for i, tok in enumerate(VOCAB)],
    )
    entropy = {t: float(-(d * np.log2(d)).sum()) for t, d in dists.items()}
    show("entropy (bits)", {f"T={t}": round(e, 2) for t, e in entropy.items()})

    step(3, "Top-k and top-p cut off the unlikely tail")
    base = softmax_t(LOGITS, 1.0)
    table(
        ["token", "T=1", "top-k=3", "top-p=0.9"],
        [
            [tok, a, b, c]
            for tok, a, b, c in zip(
                VOCAB, fmt(base), fmt(top_k(base, 3)), fmt(top_p(base, 0.9)), strict=True
            )
        ],
    )
    print("  top-p adapts: a confident model keeps few tokens, an unsure model keeps many.")

    step(4, "1,000 samples under each setting")
    settings = {
        "greedy (T -> 0)": softmax_t(LOGITS, 0.0),
        "T=0.7": softmax_t(LOGITS, 0.7),
        "T=1.0": base,
        "T=1.5": softmax_t(LOGITS, 1.5),
        "T=1.0, top-p=0.9": top_p(base, 0.9),
    }
    for name, probs in settings.items():
        show(name, sample_counts(probs, 1000, seed=1))

    step(5, "Same settings, different seeds")
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        show(
            f"seed {seed}: 8 draws at T=1",
            [VOCAB[i] for i in rng.choice(len(VOCAB), size=8, p=base)],
        )

    step(6, "Why API outputs vary even at temperature 0")
    print(
        "  - Sampling (T > 0) is random by design; a seed fixes it only where the provider supports one."
    )
    print("  - Floating-point sums differ with batch size and hardware, so near-ties can flip.")
    print(
        "  - Providers update models behind the same name. Pin versions; test with fakes (Module 04)."
    )


if __name__ == "__main__":
    run_main(main)
