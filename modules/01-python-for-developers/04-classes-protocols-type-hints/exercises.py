"""01.04 exercises: dataclasses, Enums, Protocols. Run the checks with:

    uv run pytest modules/01-python-for-developers/04-classes-protocols-type-hints --target=exercises

Also type-check your file: uv run mypy --strict modules/01-python-for-developers/04-classes-protocols-type-hints/exercises.py
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol


# Exercise 1 (easy)
@dataclass(frozen=True)
class Money:
    """An immutable amount in one currency. Use Decimal, never float, for money.

    Implement:
      - __post_init__: raise ValueError if currency is not a 3-letter uppercase code
      - __add__(other): return a new Money; raise ValueError if currencies differ
      - __str__: "59.95 USD" (always two decimal places)
    Money(Decimal("10.5"), "USD") + Money(Decimal("0.25"), "USD") == Money(Decimal("10.75"), "USD")
    """

    amount: Decimal
    currency: str

    def __post_init__(self) -> None:
        raise NotImplementedError("TODO: exercise 1")

    def __add__(self, other: "Money") -> "Money":
        raise NotImplementedError("TODO: exercise 1")

    def __str__(self) -> str:
        raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
class Classifier(Protocol):
    """Anything that can label a ticket text with a category."""

    def classify(self, text: str) -> str: ...


class KeywordClassifier:
    """Implement a Classifier without inheriting from it.

    __init__(rules): rules maps category -> list of keywords, e.g.
        {"billing": ["charged", "invoice"], "shipping": ["tracking", "delivered"]}
    classify(text): return the category whose keywords appear most often in the lowercased
        text (count every occurrence). Ties go to the category listed first in `rules`.
        Return "other" if no keyword matches.
    """

    def __init__(self, rules: dict[str, list[str]]) -> None:
        raise NotImplementedError("TODO: exercise 2")

    def classify(self, text: str) -> str:
        raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def accuracy(classifier: Classifier, labeled: list[tuple[str, str]]) -> float:
    """Fraction of (text, expected_category) pairs the classifier gets right, 0.0 to 1.0.
    Return 0.0 for an empty list. Accept ANY object with a matching classify method.
    (Module 04.05 uses exactly this shape to compare prompt variants.)
    """
    raise NotImplementedError("TODO: exercise 3")
