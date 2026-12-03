"""03.02: Embeddings: words and sentences as vectors, and cosine similarity from scratch.

Computes cosine similarity by hand, then embeds support tickets with a local sentence-transformers
model (all-MiniLM-L6-v2, 384 dimensions). Shows that texts with no words in common can still be
close in meaning, and re-runs 02.01's "new phrasing" test with a nearest-centroid classifier on
embeddings, versus 50% for the word-counting model.

Run it with:
    uv run python modules/03-language-models/02-embeddings/main.py
"""

import csv
import math
from collections import defaultdict

from common import exit_missing, run_main
from common.config import DATA_DIR
from common.llm import EmbeddingProvider, get_embedder
from common.utils import banner, show, step, table

try:
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "nlp")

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


def cosine(a: list[float], b: list[float]) -> float:
    """cos(theta) = (a . b) / (|a| |b|): 1 = same direction, 0 = unrelated, -1 = opposite."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def load_tickets() -> list[dict[str, str]]:
    with (DATA_DIR / "support_tickets.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def centroids(vectors: np.ndarray, labels: list[str]) -> tuple[list[str], np.ndarray]:
    """Average vector per label, re-normalized: a one-line 'model' of each category."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    names = sorted(groups)
    means = np.stack([vectors[groups[n]].mean(axis=0) for n in names])
    return names, means / np.linalg.norm(means, axis=1, keepdims=True)


def main(embedder: EmbeddingProvider | None = None) -> None:
    banner("03.02 Embeddings and cosine similarity")

    step(1, "Cosine similarity by hand")
    # Toy 3-d vectors with made-up axes [about money, about delivery, about damage]
    toy = {
        "refund": [0.9, 0.1, 0.2],
        "invoice": [0.95, 0.05, 0.0],
        "tracking": [0.1, 0.95, 0.1],
        "torn": [0.2, 0.1, 0.95],
    }
    table(
        ["pair", "cosine"],
        [
            [f"{a} / {b}", f"{cosine(toy[a], toy[b]):.3f}"]
            for a, b in [("refund", "invoice"), ("refund", "tracking"), ("tracking", "torn")]
        ],
    )

    step(2, "Load an embedding model")
    embedder = embedder or get_embedder("sentence-transformers")
    show("model", getattr(embedder, "model", embedder.name))
    show("dimensions", embedder.dimension)

    step(3, "Similar meaning, different words")
    phrases = [
        "You billed me two times for one jacket",
        "I was charged twice for order HP-207604",
        "Two jackets arrived instead of one",
        "My tent leaked in the rain",
    ]
    vectors = np.array(embedder.embed(phrases))
    sims = vectors @ vectors.T  # vectors are unit length, so dot product = cosine
    table(
        ["phrase", *[f"#{i}" for i in range(len(phrases))]],
        [
            [f"#{i} {p[:36]}", *[f"{s:.2f}" for s in row]]
            for i, (p, row) in enumerate(zip(phrases, sims, strict=True))
        ],
    )

    step(4, "Classify new phrasings by the nearest category centroid")
    tickets = load_tickets()
    ticket_vecs = np.array(embedder.embed([f"{t['subject']}. {t['body']}" for t in tickets]))
    names, cents = centroids(ticket_vecs, [t["category"] for t in tickets])
    queries = np.array(embedder.embed([text for text, _ in NEW_PHRASING]))
    predicted = [names[i] for i in (queries @ cents.T).argmax(axis=1)]
    rows = [
        [text[:44], truth, p if p == truth else f"{p} (x)"]
        for (text, truth), p in zip(NEW_PHRASING, predicted, strict=True)
    ]
    table(["message", "truth", "nearest centroid"], rows)
    correct = sum(p == truth for p, (_, truth) in zip(predicted, NEW_PHRASING, strict=True))
    show(
        "accuracy on new phrasing",
        f"{correct}/{len(NEW_PHRASING)} = {correct / len(NEW_PHRASING):.0%}",
    )
    show("02.01 word counting, same set", "6/12 = 50%")


if __name__ == "__main__":
    run_main(main)
