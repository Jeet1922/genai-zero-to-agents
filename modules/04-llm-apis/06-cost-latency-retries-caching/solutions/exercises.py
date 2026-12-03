"""Reference solutions for 04.06."""

import math
import random


def request_cost(
    input_tokens: int,
    output_tokens: int,
    price_in: float,
    price_out: float,
    cached_input_tokens: int = 0,
    cached_discount: float = 0.9,
) -> float:
    if cached_input_tokens > input_tokens:
        raise ValueError("cached tokens cannot exceed input tokens")
    fresh = input_tokens - cached_input_tokens
    cost_in = (fresh + cached_input_tokens * (1 - cached_discount)) * price_in
    return (cost_in + output_tokens * price_out) / 1e6


def nearest_rank_percentile(values: list[float], p: float) -> float:
    if not values or not 0 <= p <= 100:
        raise ValueError("need values and 0 <= p <= 100")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def full_jitter_delays(attempts: int, base: float, cap: float, rng: random.Random) -> list[float]:
    return [rng.uniform(0, min(cap, base * 2 ** (n - 1))) for n in range(1, attempts + 1)]
