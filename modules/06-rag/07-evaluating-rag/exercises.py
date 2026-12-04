"""06.07 exercises: deterministic answer metrics and an evaluation summary. Run the checks with:

uv run pytest modules/06-rag/07-evaluating-rag --target=exercises
"""

from typing import Any


# Exercise 1 (easy)
def normalize_answer(text: str) -> str:
    """SQuAD-style normalization, in this order:

    1. lowercase
    2. remove every ASCII punctuation character (string.punctuation)
    3. remove the articles "a", "an", "the" as whole words
    4. collapse runs of whitespace to single spaces and strip the ends

    "The refund is issued within 5 business days." -> "refund is issued within 5 business days"
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 between two answers, after normalize_answer().

    Split both normalized strings on whitespace. Shared tokens are counted with multiplicity
    (a token that appears twice in both counts twice; Counter & Counter does this).
    precision = shared / prediction tokens, recall = shared / reference tokens,
    F1 = 2 * precision * recall / (precision + recall).
    If either side has no tokens, return 1.0 when both are empty, else 0.0.
    Return 0.0 when nothing is shared.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def summarize(results: list[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    """Aggregate per-question evaluation records by question type.

    Each record has the keys:
        type           str, e.g. "lookup" or "unanswerable"
        retrieval_hit  bool, or None when retrieval is not measured (unanswerable questions)
        correct        bool
        faithful       bool, or None when the faithfulness judge was skipped

    Return one entry per type, in order of first appearance, then a final "overall" entry over
    all records. Each entry is:
        {
            "n": number of records,
            "retrieval_hit_rate": mean of retrieval_hit over records where it is not None
                                  (None if there are no such records),
            "correct_rate": mean of correct,
            "faithful_judged": number of records where faithful is not None,
            "faithful_rate": mean of faithful over those records (None if there are none),
        }
    An empty input returns {"overall": {"n": 0, ... every rate None ..., "faithful_judged": 0}}
    with "correct_rate" also None.
    """
    raise NotImplementedError("TODO: exercise 3")
