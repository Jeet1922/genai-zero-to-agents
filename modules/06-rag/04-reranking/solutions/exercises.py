"""Reference solutions for 06.04."""

from collections.abc import Callable, Collection, Sequence


def rerank(candidates: Sequence[str], scores: Sequence[float]) -> list[str]:
    if len(candidates) != len(scores):
        raise ValueError(f"{len(candidates)} candidates but {len(scores)} scores")
    # sorted() is stable, so equal scores keep the stage 1 order.
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return [candidates[i] for i in order]


def rank_of_first_relevant(docs: Sequence[str], relevant: Collection[str]) -> int | None:
    for rank, doc in enumerate(docs, start=1):
        if doc in relevant:
            return rank
    return None


def two_stage(
    query: str,
    retrieve: Callable[[str, int], list[str]],
    score: Callable[[str, list[str]], list[float]],
    k_retrieve: int,
    k_final: int,
) -> list[str]:
    if k_final > k_retrieve:
        raise ValueError(f"k_final ({k_final}) cannot exceed k_retrieve ({k_retrieve})")
    candidates = retrieve(query, k_retrieve)[:k_retrieve]
    if not candidates:
        return []
    scores = score(query, candidates)
    if len(scores) != len(candidates):
        raise ValueError(f"{len(candidates)} candidates but {len(scores)} scores")
    return rerank(candidates, scores)[:k_final]
