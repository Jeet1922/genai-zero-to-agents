"""06.07 reference solutions."""

import re
import string
from collections import Counter
from typing import Any

ARTICLES = re.compile(r"\b(a|an|the)\b")
PUNCTUATION = set(string.punctuation)


# Exercise 1 (easy)
def normalize_answer(text: str) -> str:
    text = "".join(ch for ch in text.lower() if ch not in PUNCTUATION)
    return " ".join(ARTICLES.sub(" ", text).split())


# Exercise 2 (medium)
def token_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize_answer(prediction).split(), normalize_answer(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    same = sum((Counter(pred) & Counter(ref)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


# Exercise 3 (hard)
def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _entry(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    hits = [bool(r["retrieval_hit"]) for r in records if r["retrieval_hit"] is not None]
    faithful = [bool(r["faithful"]) for r in records if r["faithful"] is not None]
    return {
        "n": len(records),
        "retrieval_hit_rate": _rate(hits),
        "correct_rate": _rate([bool(r["correct"]) for r in records]),
        "faithful_judged": len(faithful),
        "faithful_rate": _rate(faithful),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    groups: dict[str, list[dict[str, Any]]] = {}  # dicts keep insertion order
    for record in results:
        groups.setdefault(record["type"], []).append(record)
    summary = {qtype: _entry(records) for qtype, records in groups.items()}
    summary["overall"] = _entry(list(results))
    return summary
