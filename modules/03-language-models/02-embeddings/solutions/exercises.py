"""Reference solutions for 03.02."""

import math
from collections import defaultdict

import numpy as np


def cosine(a: list[float], b: list[float]) -> float:
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / (norm_a * norm_b)


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _normalize(a) @ _normalize(b).T


def knn_classify(
    train: np.ndarray, labels: list[str], queries: np.ndarray, k: int = 3
) -> list[str]:
    sims = similarity_matrix(queries, train)
    result = []
    for row in sims:
        top = np.argsort(row)[::-1][:k]
        votes: dict[str, list[float]] = defaultdict(list)
        for i in top:
            votes[labels[i]].append(float(row[i]))
        result.append(max(votes, key=lambda label: (len(votes[label]), sum(votes[label]))))
    return result
