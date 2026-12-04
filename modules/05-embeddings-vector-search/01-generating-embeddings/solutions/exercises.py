"""Reference solutions for 05.01."""

import hashlib
import math
from collections.abc import Iterator, Sequence

from common.llm import EmbeddingProvider

BYTES_PER_NUMBER = {"float64": 8.0, "float32": 4.0, "float16": 2.0, "int8": 1.0, "binary": 1 / 8}


def bytes_needed(n: int, d: int, dtype: str = "float32") -> int:
    if dtype not in BYTES_PER_NUMBER:
        raise ValueError(f"unsupported dtype {dtype!r}; use one of {sorted(BYTES_PER_NUMBER)}")
    if n < 0 or d < 0:
        raise ValueError("n and d must be non-negative")
    if dtype == "binary":
        return math.ceil(n * d / 8)
    return n * d * int(BYTES_PER_NUMBER[dtype])


def batched(texts: Sequence[str], size: int) -> Iterator[list[str]]:
    if size < 1:
        raise ValueError("batch size must be at least 1")
    for start in range(0, len(texts), size):
        yield list(texts[start : start + size])


def embed_in_batches(
    embedder: EmbeddingProvider, texts: Sequence[str], size: int
) -> list[list[float]]:
    vectors: list[list[float]] = []
    for batch in batched(texts, size):
        vectors.extend(embedder.embed(batch))
    return vectors


class EmbeddingCache:
    def __init__(self) -> None:
        self._store: dict[str, list[float]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()

    def get_or_compute(
        self, embedder: EmbeddingProvider, texts: Sequence[str]
    ) -> list[list[float]]:
        model = str(getattr(embedder, "model", embedder.name))
        keys = [self.key(model, t) for t in texts]
        # dict.fromkeys keeps first-appearance order and drops duplicates
        todo = dict.fromkeys(
            (k, t) for k, t in zip(keys, texts, strict=True) if k not in self._store
        )
        if todo:
            new_vectors = embedder.embed([t for _, t in todo])
            for (k, _), vector in zip(todo, new_vectors, strict=True):
                self._store[k] = vector
        self.misses += len(todo)
        self.hits += len(texts) - len(todo)
        return [self._store[k] for k in keys]
