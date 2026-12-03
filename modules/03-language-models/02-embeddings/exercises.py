"""03.02 exercises: vector similarity. Run the checks with:

uv run pytest modules/03-language-models/02-embeddings --target=exercises
"""

import numpy as np


# Exercise 1 (easy)
def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity in pure Python (no NumPy). Return 0.0 if either vector is all zeros."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of every row of a (n, d) with every row of b (m, d): shape (n, m).
    Vectors need not be normalized. Use matrix operations, no Python loops.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def knn_classify(
    train: np.ndarray, labels: list[str], queries: np.ndarray, k: int = 3
) -> list[str]:
    """k-nearest-neighbor classification by cosine similarity: for each query, take the k
    most similar training rows and return the majority label. Break ties by the highest
    summed similarity among the tied labels.
    """
    raise NotImplementedError("TODO: exercise 3")
