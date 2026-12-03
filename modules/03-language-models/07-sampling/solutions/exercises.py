"""Reference solutions for 03.07."""

import numpy as np


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0:
        out = np.zeros_like(logits, dtype=float)
        out[int(np.argmax(logits))] = 1.0
        return out
    z = logits / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def nucleus(probs: np.ndarray, p: float) -> np.ndarray:
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    order = np.argsort(probs)[::-1]
    cumulative = np.cumsum(probs[order])
    keep = order[: int(np.searchsorted(cumulative, p - 1e-12) + 1)]
    out = np.zeros_like(probs, dtype=float)
    out[keep] = probs[keep]
    return out / out.sum()


def sample(
    logits: np.ndarray,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    rng: np.random.Generator,
) -> int:
    if temperature == 0:
        return int(np.argmax(logits))
    probs = apply_temperature(logits, temperature)
    if top_k is not None:
        keep = np.argsort(probs)[::-1][:top_k]
        filtered = np.zeros_like(probs)
        filtered[keep] = probs[keep]
        probs = filtered / filtered.sum()
    if top_p is not None:
        probs = nucleus(probs, top_p)
    return int(rng.choice(len(probs), p=probs))
