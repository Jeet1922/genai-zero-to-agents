"""02.01: AI vs. machine learning vs. deep learning vs. generative AI.

Solves one task, routing support tickets to a category, two ways: hand-written rules (classic
AI: a human writes the logic) and a model that learns word weights from labeled examples
(machine learning: the data writes the logic). Both are scored on the same held-out tickets.

Run it with:
    uv run python modules/02-ai-foundations/01-ai-ml-dl-genai/main.py
"""

import csv
import math
import re
from collections import Counter, defaultdict

from common import run_main
from common.config import DATA_DIR
from common.utils import banner, show, step, table

Ticket = dict[str, str]
WORD = re.compile(r"[a-z]+")

# Classic AI: an expert writes the rules.
RULES = {
    "shipping": ["tracking", "delivered", "transit", "ship", "address"],
    "returns": ["return", "exchange", "refund"],
    "billing": ["charged", "invoice", "price", "promo", "charge"],
    "product_defect": ["broke", "leak", "defect", "warranty", "damaged", "snapped"],
    "account": ["log in", "password", "account", "email", "points"],
    "sizing": ["size", "fit", "wide", "torso"],
}


# Messages written in words the dataset never uses. The 500 course tickets come from templates,
# so both approaches score perfectly on them; real customers are less predictable.
NEW_PHRASING = [
    ("The box never showed up and it has been two weeks", "shipping"),
    ("Courier left my parcel at the wrong house", "shipping"),
    ("You billed me two times for one jacket", "billing"),
    ("Why is there an extra $40 on my statement?", "billing"),
    ("The stove valve is spewing gas", "product_defect"),
    ("Tent pole cracked on the second night", "product_defect"),
    ("I want my money back, sending the pack back", "returns"),
    ("Can I swap these boots for a larger pair?", "returns"),
    ("I forgot my login and the reset email never arrives", "account"),
    ("Please erase everything you store about me", "account"),
    ("Is the jacket roomy enough to layer a fleece under it?", "sizing"),
    ("Do these run small? I'm a 10.5 usually", "sizing"),
]


def load_split() -> tuple[list[Ticket], list[Ticket]]:
    """Deterministic 80/20 split: tickets whose number ends in 0 or 5 are held out for testing."""
    with (DATA_DIR / "support_tickets.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    test = [r for r in rows if r["ticket_id"][-1] in "05"]
    train = [r for r in rows if r["ticket_id"][-1] not in "05"]
    return train, test


def text_of(ticket: Ticket) -> str:
    return f"{ticket['subject']} {ticket['body']}".lower()


def rule_classify(text: str) -> str:
    scores = {cat: sum(text.count(k) for k in keys) for cat, keys in RULES.items()}
    best = max(scores, key=lambda c: scores[c])
    return best if scores[best] > 0 else "shipping"  # fallback: the most common category


class WordWeightModel:
    """A tiny Naive Bayes classifier: learns how strongly each word signals each category.

    Training = counting. Prediction = adding up log-probabilities of the words in the text.
    No rule was written by hand; everything comes from the labeled examples.
    """

    def fit(self, texts: list[str], labels: list[str]) -> "WordWeightModel":
        self.word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.label_counts = Counter(labels)
        for text, label in zip(texts, labels, strict=True):
            self.word_counts[label].update(WORD.findall(text))
        self.vocab = {w for c in self.word_counts.values() for w in c}
        return self

    def log_score(self, text: str, label: str) -> float:
        counts = self.word_counts[label]
        total = sum(counts.values())
        prior = math.log(self.label_counts[label] / sum(self.label_counts.values()))
        # Laplace smoothing (+1) so an unseen word doesn't zero out a category.
        return prior + sum(
            math.log((counts[w] + 1) / (total + len(self.vocab))) for w in WORD.findall(text)
        )

    def predict(self, text: str) -> str:
        return max(self.label_counts, key=lambda label: self.log_score(text, label))

    def top_words(self, label: str, n: int = 5) -> list[str]:
        """Words most characteristic of `label` relative to all categories."""
        all_counts: Counter[str] = sum(self.word_counts.values(), Counter())
        ratio = {
            w: (self.word_counts[label][w] + 1) / (all_counts[w] + len(self.label_counts))
            for w in self.word_counts[label]
            if all_counts[w] >= 5
        }
        return sorted(ratio, key=lambda w: ratio[w], reverse=True)[:n]


def accuracy(predictions: list[str], labels: list[str]) -> float:
    return sum(p == y for p, y in zip(predictions, labels, strict=True)) / len(labels)


def main() -> None:
    banner("02.01 AI vs. ML vs. deep learning vs. generative AI")

    step(1, "One task: route a ticket to the right team")
    train, test = load_split()
    show("training tickets", len(train))
    show("held-out test tickets", len(test))
    show("example", f"{test[0]['subject']!r} -> {test[0]['category']}")

    step(2, "Classic AI: hand-written rules")
    rule_preds = [rule_classify(text_of(t)) for t in test]
    labels = [t["category"] for t in test]
    show("rule accuracy on test set", f"{accuracy(rule_preds, labels):.1%}")
    misses = [
        (t["subject"], p, t["category"])
        for t, p in zip(test, rule_preds, strict=True)
        if p != t["category"]
    ]
    for subject, pred, truth in misses[:3]:
        show("  miss", f"{subject[:42]!r}: predicted {pred}, actually {truth}")

    step(3, "Machine learning: learn word weights from labeled examples")
    model = WordWeightModel().fit([text_of(t) for t in train], [t["category"] for t in train])
    ml_preds = [model.predict(text_of(t)) for t in test]
    show("vocabulary learned", f"{len(model.vocab)} words")
    show("ML accuracy on test set", f"{accuracy(ml_preds, labels):.1%}")
    table(
        ["category", "words the model learned to trust"],
        [[c, ", ".join(model.top_words(c))] for c in sorted(RULES)],
    )

    step(4, "New phrasing: does either approach generalize?")
    texts = [t.lower() for t, _ in NEW_PHRASING]
    truth = [label for _, label in NEW_PHRASING]
    rows = []
    for (text, label), r, m in zip(
        NEW_PHRASING,
        [rule_classify(t) for t in texts],
        [model.predict(t) for t in texts],
        strict=True,
    ):
        rows.append(
            [text[:44], label, r if r == label else f"{r} (x)", m if m == label else f"{m} (x)"]
        )
    table(["message", "truth", "rules", "learned"], rows)
    show("rules accuracy", f"{accuracy([rule_classify(t) for t in texts], truth):.0%}")
    show("learned accuracy", f"{accuracy([model.predict(t) for t in texts], truth):.0%}")
    print(
        print(
            "  Both only know words they have seen. Embeddings (03.02) and LLMs (Module 04) help."
        )
    )

    step(5, "Where deep learning and generative AI fit")
    table(
        ["approach", "who writes the logic", "output", "this course"],
        [
            ["rules (classic AI)", "a person", "label", "step 2"],
            ["machine learning", "learned from labeled data", "label / number", "02.02-02.06"],
            ["deep learning", "learned, many layers", "label / number / vector", "02.04-03.05"],
            [
                "generative AI",
                "learned from huge unlabeled text",
                "new text, code, images",
                "03.06 onward",
            ],
        ],
    )


if __name__ == "__main__":
    run_main(main)
