"""Reference solutions for 01.04."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol


@dataclass(frozen=True)
class Money:
    amount: Decimal
    currency: str

    def __post_init__(self) -> None:
        if len(self.currency) != 3 or not self.currency.isalpha() or not self.currency.isupper():
            raise ValueError(f"currency must be a 3-letter code like 'USD', got {self.currency!r}")

    def __add__(self, other: "Money") -> "Money":
        if other.currency != self.currency:
            raise ValueError(f"cannot add {other.currency} to {self.currency}")
        return Money(self.amount + other.amount, self.currency)

    def __str__(self) -> str:
        return f"{self.amount:.2f} {self.currency}"


class Classifier(Protocol):
    def classify(self, text: str) -> str: ...


class KeywordClassifier:
    def __init__(self, rules: dict[str, list[str]]) -> None:
        self.rules = {category: [k.lower() for k in words] for category, words in rules.items()}

    def classify(self, text: str) -> str:
        lowered = text.lower()
        best, best_score = "other", 0
        for category, words in self.rules.items():  # dicts keep insertion order
            score = sum(lowered.count(word) for word in words)
            if score > best_score:  # strict >, so earlier categories win ties
                best, best_score = category, score
        return best


def accuracy(classifier: Classifier, labeled: list[tuple[str, str]]) -> float:
    if not labeled:
        return 0.0
    correct = sum(classifier.classify(text) == expected for text, expected in labeled)
    return correct / len(labeled)
