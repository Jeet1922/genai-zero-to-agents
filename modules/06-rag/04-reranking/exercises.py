"""06.04 exercises: the pieces of a two-stage retriever. Run the checks with:

uv run pytest modules/06-rag/04-reranking --target=exercises
"""

from collections.abc import Callable, Collection, Sequence


# Exercise 1 (easy)
def rerank(candidates: Sequence[str], scores: Sequence[float]) -> list[str]:
    """Return the candidate ids sorted by score, highest first.

    The sort must be stable: candidates with equal scores keep their original (stage 1) order.
    scores[i] belongs to candidates[i]. Raise ValueError if the two lengths differ.

    rerank(["a", "b", "c"], [0.1, 0.9, 0.1]) -> ["b", "a", "c"]
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def rank_of_first_relevant(docs: Sequence[str], relevant: Collection[str]) -> int | None:
    """1-based position of the first item of `docs` that is in `relevant`, or None.

    rank_of_first_relevant(["faq.html", "returns-policy.md"], {"returns-policy.md"}) -> 2
    An empty `docs` or `relevant` gives None.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def two_stage(
    query: str,
    retrieve: Callable[[str, int], list[str]],
    score: Callable[[str, list[str]], list[float]],
    k_retrieve: int,
    k_final: int,
) -> list[str]:
    """Retrieve-then-rerank. Return the ids of the final top `k_final` results.

    1. retrieve(query, k_retrieve) returns up to k_retrieve candidate ids (cheap, recall-oriented).
    2. score(query, candidates) returns one score per candidate (expensive, precision-oriented).
       Call it exactly once, with all candidates, and do not call it at all when there are none.
    3. Sort the candidates by score, highest first, stable on ties; keep the first k_final.

    Raise ValueError if k_final > k_retrieve (stage 2 cannot return more than stage 1 found)
    or if `score` returns a different number of scores than there are candidates.
    """
    raise NotImplementedError("TODO: exercise 3")
