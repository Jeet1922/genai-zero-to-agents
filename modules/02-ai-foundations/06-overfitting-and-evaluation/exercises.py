"""02.06 exercises: metrics and splits from scratch. Run the checks with:

uv run pytest modules/02-ai-foundations/06-overfitting-and-evaluation --target=exercises
"""

from collections.abc import Sequence


# Exercise 1 (easy)
def confusion_counts(y_true: Sequence[str], y_pred: Sequence[str], positive: str) -> dict[str, int]:
    """Return {"tp": ..., "fp": ..., "fn": ..., "tn": ...} treating `positive` as the positive class."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def precision_recall_f1(
    y_true: Sequence[str], y_pred: Sequence[str], positive: str
) -> tuple[float, float, float]:
    """Precision, recall, and F1 for the positive class. Define 0/0 as 0.0 (no crash)."""
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def stratified_split(
    labels: Sequence[str], fractions: tuple[float, float, float] = (0.6, 0.2, 0.2), seed: int = 0
) -> tuple[list[int], list[int], list[int]]:
    """Split row INDEXES into train/validation/test so each label keeps (about) the same share
    in every part. For each label: shuffle its indexes with random.Random(seed), give the first
    round(n * fractions[0]) to train, the next round(n * fractions[1]) to validation, the rest
    to test. Return three sorted lists that together contain every index exactly once.
    Raise ValueError if fractions don't sum to 1 (within 1e-9).
    """
    raise NotImplementedError("TODO: exercise 3")
