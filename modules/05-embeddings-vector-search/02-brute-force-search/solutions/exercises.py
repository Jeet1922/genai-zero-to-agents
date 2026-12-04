"""Reference solutions for 05.02."""

from collections.abc import Sequence

import numpy as np


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores)
    if k <= 0:
        return np.array([], dtype=np.intp)
    if k >= len(scores):
        return np.argsort(-scores, kind="stable")
    top = np.argpartition(-scores, k - 1)[:k]
    return top[np.argsort(-scores[top], kind="stable")]


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("recall is undefined without relevant documents")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for position, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1 / position
    return 0.0


class VectorIndex:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._positions: dict[str, int] = {}
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        rows = np.asarray(vectors, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[0] != len(ids):
            raise ValueError("vectors must have shape (len(ids), d)")
        if self._matrix is not None and rows.shape[1] != self._matrix.shape[1]:
            raise ValueError(f"expected dimension {self._matrix.shape[1]}, got {rows.shape[1]}")
        if len(set(ids)) != len(ids) or any(i in self._positions for i in ids):
            raise ValueError("ids must be unique")
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("cannot normalize an all-zero vector")
        rows = rows / norms
        self._matrix = rows if self._matrix is None else np.vstack([self._matrix, rows])
        for i in ids:
            self._positions[i] = len(self._ids)
            self._ids.append(i)

    def search(self, vector: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        if self._matrix is None or not self._ids or k <= 0:
            return []
        query = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(query))
        if norm == 0:
            raise ValueError("cannot normalize an all-zero query")
        scores = self._matrix @ (query / norm)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top]

    def remove(self, id: str) -> None:
        if id not in self._positions:
            raise KeyError(id)
        position = self._positions.pop(id)
        assert self._matrix is not None
        self._matrix = np.delete(self._matrix, position, axis=0)
        del self._ids[position]
        # every id after the removed row moves up by one
        self._positions = {i: p for p, i in enumerate(self._ids)}
