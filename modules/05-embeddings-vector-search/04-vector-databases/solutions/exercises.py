"""Reference solutions for 05.04."""

import math
from collections.abc import Sequence
from typing import Any


def to_pgvector_literal(vector: Sequence[float]) -> str:
    if len(vector) == 0:
        raise ValueError("pgvector needs at least one dimension")
    values = [float(x) for x in vector]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("pgvector does not accept NaN or infinity")
    # repr(float) is the shortest text that round-trips exactly: 0.1 -> "0.1", 1 -> "1.0".
    return "[" + ",".join(repr(v) for v in values) + "]"


def _condition(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, list | tuple):
        if not value:
            raise ValueError(f"empty list for '{key}' would match nothing")
        return {key: {"$in": list(value)}}
    return {key: value}


def build_where(filters: dict[str, Any]) -> dict[str, Any] | None:
    conditions = [_condition(key, value) for key, value in filters.items()]
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._vectors: dict[str, list[float]] = {}
        self._norms: dict[str, float] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self._dimension: int | None = None

    def upsert(
        self, id: str, vector: Sequence[float], metadata: dict[str, Any] | None = None
    ) -> None:
        values = [float(x) for x in vector]
        if self._dimension is None:
            self._dimension = len(values)
        elif len(values) != self._dimension:
            raise ValueError(f"expected {self._dimension} dimensions, got {len(values)}")
        self._vectors[id] = values
        self._norms[id] = _norm(values)  # computed once at write time, reused by every query
        self._metadata[id] = dict(metadata or {})

    def delete(self, id: str) -> bool:
        if id not in self._vectors:
            return False
        del self._vectors[id], self._norms[id], self._metadata[id]
        return True

    def _matches(self, id: str, where: dict[str, Any] | None) -> bool:
        meta = self._metadata[id]
        return all(key in meta and meta[key] == value for key, value in (where or {}).items())

    def query(
        self, vector: Sequence[float], k: int = 3, where: dict[str, Any] | None = None
    ) -> list[tuple[str, float]]:
        q = [float(x) for x in vector]
        if self._dimension is not None and len(q) != self._dimension:
            raise ValueError(f"expected {self._dimension} dimensions, got {len(q)}")
        q_norm = _norm(q)
        scored = []
        for id, stored in self._vectors.items():
            if not self._matches(id, where):  # filter first, then rank
                continue
            denom = q_norm * self._norms[id]
            score = sum(a * b for a, b in zip(q, stored, strict=True)) / denom if denom else 0.0
            scored.append((id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[: max(k, 0)]

    def __len__(self) -> int:
        return len(self._vectors)
