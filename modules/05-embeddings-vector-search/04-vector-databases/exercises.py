"""05.04 exercises: talking to vector databases. Run the checks with:

uv run pytest modules/05-embeddings-vector-search/04-vector-databases --target=exercises
"""

from collections.abc import Sequence
from typing import Any


# Exercise 1 (easy)
def to_pgvector_literal(vector: Sequence[float]) -> str:
    """The text form pgvector accepts, e.g. [0.1, 0.2] -> "[0.1,0.2]" (no spaces).

    Write each number as a float (1 -> "1.0"). Raise ValueError for an empty vector or for
    NaN / infinity, which pgvector rejects.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def build_where(filters: dict[str, Any]) -> dict[str, Any] | None:
    """Turn simple filters into a Chroma `where` dict.

    - {}                                  -> None (no filter)
    - {"doc": "faq.html"}                 -> {"doc": "faq.html"}
    - {"doc": ["a.md", "b.md"]}           -> {"doc": {"$in": ["a.md", "b.md"]}}
    - more than one key                   -> {"$and": [<one condition per key>, ...]}
      in the dict's insertion order, e.g.
      {"doc_type": "md", "doc": ["a.md"]} -> {"$and": [{"doc_type": "md"},
                                                       {"doc": {"$in": ["a.md"]}}]}
    Tuples count as lists. An empty list raises ValueError (it would match nothing).
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
class InMemoryVectorStore:
    """A tiny vector store with the same core operations as Chroma or pgvector.

    - upsert(id, vector, metadata=None): insert, or replace the vector and metadata of an id.
      All vectors must have the same dimension (raise ValueError otherwise).
    - delete(id) -> bool: remove an id; return False if it was not there.
    - query(vector, k=3, where=None) -> list[tuple[str, float]]: (id, cosine similarity) pairs,
      best first, ties broken by id. `where` is a dict of exact-match metadata filters
      ({"doc": "faq.html"}); apply it BEFORE ranking so k results come back whenever k records
      match. A zero vector has similarity 0.0 with everything.
    - len(store): number of records.
    """

    def __init__(self) -> None:
        raise NotImplementedError("TODO: exercise 3")

    def upsert(
        self, id: str, vector: Sequence[float], metadata: dict[str, Any] | None = None
    ) -> None:
        raise NotImplementedError("TODO: exercise 3")

    def delete(self, id: str) -> bool:
        raise NotImplementedError("TODO: exercise 3")

    def query(
        self, vector: Sequence[float], k: int = 3, where: dict[str, Any] | None = None
    ) -> list[tuple[str, float]]:
        raise NotImplementedError("TODO: exercise 3")

    def __len__(self) -> int:
        raise NotImplementedError("TODO: exercise 3")
