"""Reference solutions for 05.03."""

from collections.abc import Sequence

import numpy as np


def recall_at_k(approx_ids: np.ndarray, exact_ids: np.ndarray, k: int) -> float:
    if len(exact_ids) == 0:
        return 0.0
    total = 0.0
    for approx, exact in zip(approx_ids, exact_ids, strict=True):
        found = {int(i) for i in approx[:k]} - {-1}
        total += len(found & {int(i) for i in exact[:k]}) / k
    return total / len(exact_ids)


def build_knn_graph(vectors: np.ndarray, k: int) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    n = len(vectors)
    if k < 1 or k >= n:
        raise ValueError(f"k must be between 1 and n - 1 = {n - 1}")
    squared = (vectors**2).sum(axis=1)
    dist = squared[:, None] + squared[None, :] - 2 * vectors @ vectors.T
    np.fill_diagonal(dist, np.inf)
    nearest = np.argpartition(dist, k - 1, axis=1)[:, :k]
    order = np.argsort(np.take_along_axis(dist, nearest, axis=1), axis=1)
    return np.take_along_axis(nearest, order, axis=1)


def greedy_search(
    graph: np.ndarray | Sequence[Sequence[int]],
    vectors: np.ndarray,
    query: np.ndarray,
    start: int,
    max_steps: int = 100,
) -> tuple[int, int]:
    current = start
    current_dist = float(np.linalg.norm(vectors[current] - query))
    computations = 1
    for _ in range(max_steps):
        neighbors = np.asarray(graph[current], dtype=np.intp)
        if len(neighbors) == 0:
            break
        dists = np.linalg.norm(vectors[neighbors] - query, axis=1)
        computations += len(neighbors)
        best = int(np.argmin(dists))
        if dists[best] >= current_dist:
            break
        current, current_dist = int(neighbors[best]), float(dists[best])
    return current, computations
