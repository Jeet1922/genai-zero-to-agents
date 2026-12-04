"""Reference solutions for 05.05."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def bm25_scores(
    query_tokens: Sequence[str],
    docs_tokens: Sequence[Sequence[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n_docs = len(docs_tokens)
    if n_docs == 0:
        return []
    counts = [Counter(tokens) for tokens in docs_tokens]
    lengths = [len(tokens) for tokens in docs_tokens]
    avg_len = sum(lengths) / n_docs or 1.0  # all-empty corpus: avoid dividing by zero
    df: Counter[str] = Counter()
    for c in counts:
        df.update(c.keys())
    scores = [0.0] * n_docs
    for term in query_tokens:
        if df[term] == 0:
            continue
        idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1)
        for i, c in enumerate(counts):
            tf = c[term]
            if tf:
                norm = k1 * (1 - b + b * lengths[i] / avg_len)
                scores[i] += idf * tf * (k1 + 1) / (tf + norm)
    return scores


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60, top_n: int | None = None
) -> list[tuple[str, float]]:
    fused: dict[str, float] = defaultdict(float)
    for ranked in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            fused[doc_id] += 1.0 / (k + rank)
    result = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return result if top_n is None else result[:top_n]
