"""01.10 exercises: the NumPy and pandas operations later modules rely on. Run the checks with:

uv run pytest modules/01-python-for-developers/10-numpy-and-pandas --target=exercises
"""

import numpy as np
import pandas as pd


# Exercise 1 (easy)
def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each ROW to length 1 (L2 norm). Rows that are all zeros stay all zeros.
    After this, `a @ b` of two rows equals their cosine similarity (Module 03.02).
    No Python loops. Hint: np.linalg.norm(..., axis=1, keepdims=True), np.where.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, largest first. If k > len(scores), return all.
    For large arrays use np.argpartition (O(n)) before sorting only the k winners.
    Ties: either order is fine.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def sla_report(df: pd.DataFrame, targets: dict[str, int]) -> pd.DataFrame:
    """From a tickets DataFrame (columns: priority, channel, first_response_minutes),
    return a DataFrame indexed by priority, ordered as in `targets` (only priorities that
    appear in df), with columns:
        tickets         count of tickets
        breach_rate     share of tickets with first_response_minutes > target, 0..1
        p90_minutes     90th percentile of first_response_minutes
        worst_channel   channel with the highest breach rate for that priority
                        (ties: alphabetical first)
    Do not modify `df`.
    """
    raise NotImplementedError("TODO: exercise 3")
