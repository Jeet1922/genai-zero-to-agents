"""06.05 exercises: parsing LLM lists, rank fusion, and multi-query search. Run the checks with:

uv run pytest modules/06-rag/05-query-transformation --target=exercises
"""

from collections.abc import Callable, Sequence


# Exercise 1 (easy)
def parse_lines(reply: str, max_items: int) -> list[str]:
    """Clean a "one item per line" LLM reply into at most `max_items` distinct items.

    For each line, in order:
      - strip surrounding whitespace
      - remove a leading bullet or number: "- ", "* ", "• ", "1. ", "2) ", "(3) ", "4: "
      - strip surrounding quote marks: " ' “ ” ‘ ’ `
      - skip the line if it is now empty or ends with ":" (a header like "Here are 3 ways:")
      - skip it if it equals an earlier item, ignoring case
    Stop once `max_items` items are collected. Keep each item's original casing.

    parse_lines('Here you go:\\n1. "Refund timing"\\n2. refund timing\\n- Card refund', 5)
        -> ["Refund timing", "Card refund"]
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion of several ranked id lists.

    score(id) = sum over the rankings that contain id of 1 / (k + rank), rank starting at 1.
    If an id appears twice in one ranking, only its first (best) position counts.
    Return (id, score) pairs sorted by score descending, ties broken by id ascending.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def multi_query_search(
    question: str,
    generate: Callable[[str], list[str]],
    search: Callable[[str, int], list[str]],
    k: int,
) -> list[str]:
    """Multi-query retrieval: return the top-k passage ids after fusing all queries.

    1. queries = the original question, then the phrasings from generate(question).
       Drop phrasings that repeat an earlier query (ignoring case and surrounding whitespace),
       and drop empty ones. The original question is always searched.
    2. Run search(query, k) once per query.
    3. Fuse the rankings with RRF (k=60) and return the first k ids.
    """
    raise NotImplementedError("TODO: exercise 3")
