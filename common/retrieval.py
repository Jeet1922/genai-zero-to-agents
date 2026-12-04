"""Small, shared retrieval helpers built in Module 05, reused by Module 06 onward.

DenseIndex is brute-force cosine search over normalized vectors (05.02). The metrics are the
golden-set measures from 05.02: a retrieved passage counts as a hit when its document is one
of the question's source documents.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from common.docs import Passage
from common.errors import require
from common.llm import EmbeddingProvider


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class DenseIndex:
    """Embed passages once; search by cosine similarity (dot product of unit vectors)."""

    def __init__(self, embedder: EmbeddingProvider, passages: Sequence[Passage]) -> None:
        self.np = require("numpy", "nlp")
        self.embedder = embedder
        self.passages = list(passages)
        vectors = self.np.asarray(embedder.embed([p.text for p in self.passages]), dtype="float32")
        norms = self.np.linalg.norm(vectors, axis=1, keepdims=True)
        self.matrix = vectors / self.np.where(norms == 0, 1, norms)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.np.asarray(self.embedder.embed([query])[0], dtype="float32")
        q = q / (self.np.linalg.norm(q) or 1.0)
        scores = self.matrix @ q
        k = min(k, len(scores))
        top = self.np.argpartition(-scores, k - 1)[:k]
        top = top[self.np.argsort(-scores[top])]
        return [Hit(self.passages[int(i)], float(scores[int(i)])) for i in top]


def recall_at_k(retrieved_docs: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 if any of the first k retrieved documents is relevant, else 0.0."""
    return float(any(doc in relevant for doc in retrieved_docs[:k]))


def reciprocal_rank(retrieved_docs: Sequence[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant document (0.0 if none is retrieved)."""
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0
