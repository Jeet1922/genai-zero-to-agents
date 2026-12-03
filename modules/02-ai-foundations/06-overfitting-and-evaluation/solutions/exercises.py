"""Reference solutions for 02.06."""

import random
from collections import defaultdict
from collections.abc import Sequence


def confusion_counts(y_true: Sequence[str], y_pred: Sequence[str], positive: str) -> dict[str, int]:
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for truth, pred in zip(y_true, y_pred, strict=True):
        if pred == positive:
            counts["tp" if truth == positive else "fp"] += 1
        else:
            counts["fn" if truth == positive else "tn"] += 1
    return counts


def precision_recall_f1(
    y_true: Sequence[str], y_pred: Sequence[str], positive: str
) -> tuple[float, float, float]:
    c = confusion_counts(y_true, y_pred, positive)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def stratified_split(
    labels: Sequence[str], fractions: tuple[float, float, float] = (0.6, 0.2, 0.2), seed: int = 0
) -> tuple[list[int], list[int], list[int]]:
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    by_label: defaultdict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        by_label[label].append(index)
    rng = random.Random(seed)
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for label in sorted(by_label):
        indexes = by_label[label]
        rng.shuffle(indexes)
        n_train = round(len(indexes) * fractions[0])
        n_val = round(len(indexes) * fractions[1])
        train += indexes[:n_train]
        val += indexes[n_train : n_train + n_val]
        test += indexes[n_train + n_val :]
    return sorted(train), sorted(val), sorted(test)
