"""03.04: Attention from scratch in NumPy: scaled dot-product attention and multi-head attention.

Implements the attention computation step by step on a six-token sentence: query/key/value
projections, scaled scores, softmax weights, the weighted sum, a causal mask, and multiple heads.
Measures why the 1/sqrt(d) scaling matters, and checks the result against PyTorch's built-in
scaled_dot_product_attention.

Run it with:
    uv run python modules/03-language-models/04-attention-from-scratch/main.py
"""

from common import exit_missing, run_main
from common.utils import banner, show, step, table

try:
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "nlp")

TOKENS = ["the", "stove", "valve", "is", "leaking", "gas"]
D_MODEL, HEADS, SEED = 16, 4, 0


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(n: int) -> np.ndarray:
    """True where attention is allowed: position i may look at positions 0..i only."""
    return np.tril(np.ones((n, n), dtype=bool))


def attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """softmax(Q K^T / sqrt(d_k)) V. Works for (n, d) or (heads, n, d) inputs."""
    d_k = q.shape[-1]
    scores = (
        q @ np.swapaxes(k, -1, -2) / np.sqrt(d_k)
    )  # (…, n, n): how well each query matches each key
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)  # blocked positions get zero weight after softmax
    weights = softmax(scores, axis=-1)  # each row sums to 1
    return weights @ v, weights


def multi_head(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    heads: int,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    d_head = d // heads

    def split(m: np.ndarray) -> np.ndarray:  # (n, d) -> (heads, n, d_head)
        return m.reshape(n, heads, d_head).transpose(1, 0, 2)

    out, weights = attention(split(x @ w_q), split(x @ w_k), split(x @ w_v), mask)
    concat = out.transpose(1, 0, 2).reshape(n, d)  # (heads, n, d_head) -> (n, d)
    return concat @ w_o, weights


def entropy(weights: np.ndarray) -> float:
    """Average entropy of attention rows in bits: high = spread out, 0 = all on one token."""
    w = np.clip(weights, 1e-12, 1)
    return float(-(w * np.log2(w)).sum(axis=-1).mean())


def main() -> None:
    banner("03.04 Attention from scratch")
    rng = np.random.default_rng(SEED)
    n = len(TOKENS)
    x = rng.normal(size=(n, D_MODEL))  # stand-in token embeddings (03.05 learns real ones)
    w_q, w_k, w_v, w_o = (
        rng.normal(scale=D_MODEL**-0.5, size=(D_MODEL, D_MODEL)) for _ in range(4)
    )

    step(1, "Project every token into a query, a key, and a value")
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    show("x / Q / K / V shapes", f"{x.shape} / {q.shape} / {k.shape} / {v.shape}")

    step(2, "Scores, softmax weights, weighted sum")
    out, weights = attention(q, k, v)
    table(
        ["query \\ key", *TOKENS],
        [[t, *[f"{w:.2f}" for w in row]] for t, row in zip(TOKENS, weights, strict=True)],
    )
    show("rows sum to", np.round(weights.sum(axis=1), 6).tolist())
    show("output shape", out.shape)

    step(3, "Causal mask: a language model may only look backwards")
    _, masked = attention(q, k, v, causal_mask(n))
    table(
        ["query \\ key", *TOKENS],
        [[t, *[f"{w:.2f}" for w in row]] for t, row in zip(TOKENS, masked, strict=True)],
    )

    step(4, "Why divide by sqrt(d_k)?")
    rows = []
    for d in (16, 256, 4096):
        qq, kk = rng.normal(size=(n, d)), rng.normal(size=(n, d))
        raw = softmax(qq @ kk.T)
        scaled = softmax(qq @ kk.T / np.sqrt(d))
        rows.append(
            [d, f"{(qq @ kk.T).std():.1f}", f"{entropy(raw):.2f}", f"{entropy(scaled):.2f}"]
        )
    table(["d_k", "score std", "entropy unscaled (bits)", "entropy scaled (bits)"], rows)
    print(
        f"  Uniform attention over {n} tokens = {np.log2(n):.2f} bits. Unscaled scores grow with d,"
    )
    print("  softmax saturates onto one token, and gradients through it vanish.")

    step(5, f"Multi-head attention: {HEADS} heads of size {D_MODEL // HEADS}")
    mh_out, mh_weights = multi_head(x, w_q, w_k, w_v, w_o, HEADS, causal_mask(n))
    show("per-head weights shape", mh_weights.shape)
    show("output shape", mh_out.shape)
    show(
        "what 'leaking' attends to most, per head",
        [TOKENS[int(i)] for i in mh_weights[:, 4, :].argmax(axis=-1)],
    )

    step(6, "Check against PyTorch")
    try:
        import torch
        import torch.nn.functional as F  # noqa: N812

        t = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
        ref = F.scaled_dot_product_attention(
            t(q), t(k), t(v), attn_mask=torch.tensor(causal_mask(n))
        )
        mine, _ = attention(q, k, v, causal_mask(n))
        show("max |numpy - torch|", f"{float((ref - t(mine)).abs().max()):.1e}")
    except ImportError:
        print("  (PyTorch not installed: uv sync --inexact --group nlp)")


if __name__ == "__main__":
    run_main(main)
