"""05.02 exercises: top-k selection, retrieval metrics, and a small vector index. Run the checks with:

uv run pytest modules/05-embeddings-vector-search/02-brute-force-search --target=exercises
"""

from collections.abc import Sequence

import numpy as np


# Exercise 1 (easy)
def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores in a 1-d array, highest first.
    If k >= len(scores), return all indices sorted by score. If k <= 0, return an empty array.
    Use np.argpartition so the cost is O(n + k log k), not a full sort.
    Example: top_k_indices(np.array([0.1, 0.9, 0.5]), 2) -> array([1, 2]).
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant documents that appear in the first k entries of `ranked`.

    `ranked` lists the document of each retrieved passage, best first; the same document may
    appear several times (several passages), but each relevant document counts once.
    Raise ValueError if `relevant` is empty.
    Example: recall_at_k(["a.md", "a.md", "b.md"], {"a.md", "c.md"}, 2) == 0.5.
    """
    raise NotImplementedError("TODO: exercise 2")


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    """1 / (1-based position of the first entry of `ranked` that is in `relevant`), or 0.0.
    Example: reciprocal_rank(["x.md", "a.md"], {"a.md"}) == 0.5.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
class VectorIndex:
    """An in-memory cosine-similarity index over string ids.

    - add(ids, vectors): vectors has shape (len(ids), d). Store each row normalized to unit
      length (as float32). Raise ValueError if the counts differ, the dimension differs from
      earlier vectors, a row is all zeros, or an id is already present (or repeated in ids).
    - search(vector, k): normalize the query and return up to k (id, cosine score) pairs,
      best first, scores as Python floats. An empty index returns [].
    - remove(id): delete one id and its vector; raise KeyError if it is not present.
    - len(index) is the number of stored vectors.
    """

    def __init__(self) -> None:
        raise NotImplementedError("TODO: exercise 3")

    def __len__(self) -> int:
        raise NotImplementedError("TODO: exercise 3")

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        raise NotImplementedError("TODO: exercise 3")

    def search(self, vector: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        raise NotImplementedError("TODO: exercise 3")

    def remove(self, id: str) -> None:
        raise NotImplementedError("TODO: exercise 3")
