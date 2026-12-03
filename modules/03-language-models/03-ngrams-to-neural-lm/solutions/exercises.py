"""Reference solutions for 03.03."""

import math
from collections import Counter, defaultdict
from itertools import pairwise


def bigram_counts(tokens: list[str]) -> dict[str, Counter[str]]:
    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for prev, nxt in pairwise(tokens):
        counts[prev][nxt] += 1
    return dict(counts)


def next_word_probs(
    counts: dict[str, Counter[str]], prev: str, vocab: list[str], k: float = 1.0
) -> dict[str, float]:
    seen = counts.get(prev, Counter())
    total = sum(seen.values())
    return {w: (seen[w] + k) / (total + k * len(vocab)) for w in vocab}


def perplexity(probabilities: list[float]) -> float:
    if not probabilities or any(p <= 0 for p in probabilities):
        raise ValueError("need a non-empty list of positive probabilities")
    return math.exp(-sum(math.log(p) for p in probabilities) / len(probabilities))
