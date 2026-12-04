"""05.03 exercises: ANN recall, a k-nearest-neighbor graph, and greedy graph search. Run the checks with:

uv run pytest modules/05-embeddings-vector-search/03-approximate-nearest-neighbor --target=exercises
"""

from collections.abc import Sequence

import numpy as np


# Exercise 1 (easy)
def recall_at_k(approx_ids: np.ndarray, exact_ids: np.ndarray, k: int) -> float:
    """Average over queries of |set(approx row[:k]) ∩ set(exact row[:k])| / k.

    Both arrays have shape (n_queries, >= k), like the ids returned by index.search(). Ids of
    -1 (FAISS's "no result") never count as a match. Return 0.0 when there are no queries.
    Example: recall_at_k(np.array([[1, 2]]), np.array([[2, 3]]), 2) == 0.5.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def build_knn_graph(vectors: np.ndarray, k: int) -> np.ndarray:
    """Brute-force k-nearest-neighbor graph by Euclidean distance.

    Return an int array of shape (n, k) whose row i holds the indices of the k points closest
    to point i, closest first, never including i itself. Raise ValueError if k < 1 or
    k >= n (there are only n - 1 other points).
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def greedy_search(
    graph: np.ndarray | Sequence[Sequence[int]],
    vectors: np.ndarray,
    query: np.ndarray,
    start: int,
    max_steps: int = 100,
) -> tuple[int, int]:
    """Greedy best-first walk on a graph. Return (best_id, distance_computations).

    - graph[i] lists the neighbor ids of node i (rows may have different lengths).
    - Begin at `start`; computing its distance to the query counts as 1 computation.
    - One step ("expansion"): compute the Euclidean distance from the query to every neighbor
      of the current node (each counts as 1 computation, even if seen before), then move to
      the closest neighbor only if it is strictly closer than the current node.
    - Stop when no neighbor is strictly closer, the node has no neighbors, or after
      max_steps expansions. Return the node you are on and the total computations.
    """
    raise NotImplementedError("TODO: exercise 3")
