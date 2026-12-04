"""05.05 exercises: keyword search and rank fusion. Run the checks with:

uv run pytest modules/05-embeddings-vector-search/05-hybrid-search --target=exercises
"""

from collections.abc import Sequence


# Exercise 1 (easy)
def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, in order. Hyphenated codes stay whole.

    "Is the HP-TENT-2P in stock?" -> ["is", "the", "hp-tent-2p", "in", "stock"]
    Punctuation separates tokens; a leading or trailing hyphen is not part of a token
    ("-ready-" -> ["ready"]).
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def bm25_scores(
    query_tokens: Sequence[str],
    docs_tokens: Sequence[Sequence[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Okapi BM25 score of every document for the query, from scratch (no libraries).

    score(d) = sum over query tokens t (repeats count again) of
        idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
    idf(t) = ln((N - df + 0.5) / (df + 0.5) + 1)

    tf = count of t in d, df = number of documents containing t, N = number of documents,
    avg_len = mean document length in tokens. Return [] for no documents; a document scores
    0.0 if it shares no token with the query.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60, top_n: int | None = None
) -> list[tuple[str, float]]:
    """Fuse ranked id lists: score(id) = sum over lists containing id of 1 / (k + rank),
    rank starting at 1. Return (id, score) pairs sorted by score descending, ties broken by
    id ascending, cut to top_n if given. If an id appears twice in one list, only its best
    (first) position in that list counts.
    """
    raise NotImplementedError("TODO: exercise 3")
