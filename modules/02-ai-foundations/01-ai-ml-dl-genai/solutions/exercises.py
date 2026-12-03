"""Reference solutions for 02.01."""

import re
from collections import Counter
from collections.abc import Callable

CUES = [
    (("generates", "writes"), "generative"),
    (("neural", "layers"), "deep_learning"),
    (("learned", "trained"), "ml"),
]


def which_approach(description: str) -> str:
    text = description.lower()
    for words, approach in CUES:
        if any(w in text for w in words):
            return approach
    return "rules"


def learn_keywords(examples: list[tuple[str, str]], per_label: int = 3) -> dict[str, list[str]]:
    per: dict[str, Counter[str]] = {}
    for text, label in examples:
        per.setdefault(label, Counter()).update(set(re.findall(r"[a-z]+", text.lower())))
    result = {}
    for label in sorted(per):
        others = set().union(*(set(c) for other, c in per.items() if other != label))
        unique = [(w, n) for w, n in per[label].items() if w not in others]
        unique.sort(key=lambda item: (-item[1], item[0]))
        result[label] = [w for w, _ in unique[:per_label]]
    return result


def evaluate(predict: object, examples: list[tuple[str, str]]) -> dict[str, float]:
    assert callable(predict)
    fn: Callable[[str], str] = predict
    correct = Counter[str]()
    totals = Counter(label for _, label in examples)
    for text, label in examples:
        if fn(text) == label:
            correct[label] += 1
    scores = {"accuracy": sum(correct.values()) / len(examples) if examples else 0.0}
    for label in sorted(totals):
        scores[f"{label}_recall"] = correct[label] / totals[label]
    return scores
