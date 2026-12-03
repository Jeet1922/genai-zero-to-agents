"""Reference solutions for 03.08."""

import math


def masked_mean_loss(token_losses: list[float], mask: list[int]) -> float:
    if len(token_losses) != len(mask) or not any(mask):
        raise ValueError("lengths must match and at least one position must count")
    kept = [loss for loss, m in zip(token_losses, mask, strict=True) if m]
    return sum(kept) / len(kept)


def _softplus_neg(x: float) -> float:
    """ln(1 + e^(-x)) without overflow."""
    return math.log1p(math.exp(-x)) if x >= 0 else -x + math.log1p(math.exp(x))


def preference_loss(r_chosen: float, r_rejected: float) -> float:
    return _softplus_neg(r_chosen - r_rejected)


def dpo_loss(
    policy_chosen: float,
    policy_rejected: float,
    ref_chosen: float,
    ref_rejected: float,
    beta: float = 0.1,
) -> float:
    margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
    return _softplus_neg(margin)
