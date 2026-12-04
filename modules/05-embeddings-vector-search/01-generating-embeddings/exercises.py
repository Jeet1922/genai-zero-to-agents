"""05.01 exercises: embedding memory, batching, and caching. Run the checks with:

uv run pytest modules/05-embeddings-vector-search/01-generating-embeddings --target=exercises
"""

from collections.abc import Iterator, Sequence

from common.llm import EmbeddingProvider


# Exercise 1 (easy)
def bytes_needed(n: int, d: int, dtype: str = "float32") -> int:
    """Bytes needed to store n vectors of d dimensions as a dense matrix.

    Supported dtypes and their size per number: "float64" 8 bytes, "float32" 4, "float16" 2,
    "int8" 1, and "binary" 1 bit (round the total up to whole bytes: n * d / 8, ceiling).
    Raise ValueError for any other dtype, or if n or d is negative.
    Example: bytes_needed(1000, 384) == 1_536_000.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def batched(texts: Sequence[str], size: int) -> Iterator[list[str]]:
    """Yield consecutive lists of at most `size` texts, in order; the last may be shorter.
    An empty input yields nothing. Raise ValueError if size < 1.
    Example: list(batched(["a", "b", "c"], 2)) == [["a", "b"], ["c"]].
    """
    raise NotImplementedError("TODO: exercise 2")


def embed_in_batches(
    embedder: EmbeddingProvider, texts: Sequence[str], size: int
) -> list[list[float]]:
    """Embed texts with one embedder.embed() call per batch from batched(texts, size) and
    return all vectors in the same order as `texts`.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
class EmbeddingCache:
    """An in-memory embedding cache that only sends uncached texts to the model.

    - key(model, text) returns the sha256 hex digest of f"{model}\\n{text}" (UTF-8 encoded).
    - The model name is `embedder.model` if the embedder has that attribute, else `embedder.name`.
    - get_or_compute(embedder, texts) returns one vector per text, in the order of `texts`.
      It calls embedder.embed() at most once, with the distinct uncached texts in order of
      first appearance, and does not call it at all when everything is cached.
    - Counters: `misses` grows by the number of texts sent to the model, `hits` by the rest,
      so each call adds exactly len(texts) to hits + misses.
    """

    def __init__(self) -> None:
        raise NotImplementedError("TODO: exercise 3")

    @staticmethod
    def key(model: str, text: str) -> str:
        raise NotImplementedError("TODO: exercise 3")

    def get_or_compute(
        self, embedder: EmbeddingProvider, texts: Sequence[str]
    ) -> list[list[float]]:
        raise NotImplementedError("TODO: exercise 3")
