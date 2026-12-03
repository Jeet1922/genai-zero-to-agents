"""04.06 exercises: the arithmetic of production LLM calls. Run the checks with:

uv run pytest modules/04-llm-apis/06-cost-latency-retries-caching --target=exercises
"""

import random


# Exercise 1 (easy)
def request_cost(
    input_tokens: int,
    output_tokens: int,
    price_in: float,
    price_out: float,
    cached_input_tokens: int = 0,
    cached_discount: float = 0.9,
) -> float:
    """USD cost of one request. Prices are per million tokens. `cached_input_tokens` of the
    input (provider-side prompt caching) are billed at (1 - cached_discount) of price_in.
    Raise ValueError if cached_input_tokens > input_tokens.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def nearest_rank_percentile(values: list[float], p: float) -> float:
    """The nearest-rank percentile: sort ascending, take the value at rank ceil(p/100 * n)
    (1-based), with p=0 giving the minimum. Raise ValueError for empty input or p outside 0..100.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def full_jitter_delays(attempts: int, base: float, cap: float, rng: random.Random) -> list[float]:
    """Delays to wait before retries 1..attempts using "full jitter" backoff:
    delay_n = rng.uniform(0, min(cap, base * 2 ** (n - 1))) for n = 1..attempts.
    Full jitter spreads retries from many clients so they don't hit the API in sync.
    """
    raise NotImplementedError("TODO: exercise 3")
