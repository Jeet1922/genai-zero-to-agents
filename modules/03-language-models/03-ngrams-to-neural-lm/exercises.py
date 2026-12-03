"""03.03 exercises: a counting language model. Run the checks with:

uv run pytest modules/03-language-models/03-ngrams-to-neural-lm --target=exercises
"""

from collections import Counter


# Exercise 1 (easy)
def bigram_counts(tokens: list[str]) -> dict[str, Counter[str]]:
    """{previous_word: Counter(next_word: count)} for every adjacent pair in tokens."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def next_word_probs(
    counts: dict[str, Counter[str]], prev: str, vocab: list[str], k: float = 1.0
) -> dict[str, float]:
    """Add-k smoothed P(word | prev) for every word in vocab: (count + k) / (total + k * |vocab|).
    Works for an unseen `prev` too (then every word gets 1/|vocab|). Probabilities sum to 1.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def perplexity(probabilities: list[float]) -> float:
    """Perplexity of a sequence given the model's probability for each actual next token:
    exp(-mean(log p)). Raise ValueError for an empty list or any p <= 0.
    A model that spreads probability evenly over V words has perplexity V.
    """
    raise NotImplementedError("TODO: exercise 3")
