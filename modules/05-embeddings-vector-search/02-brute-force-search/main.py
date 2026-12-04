"""05.02: Brute-force vector search with NumPy, and measuring retrieval quality.

Stacks every passage vector into one matrix, so searching is a single matrix-vector product
followed by a top-k selection. Runs all 40 golden questions against the company documents and
reports recall@1, recall@5, and mean reciprocal rank (MRR). Times each query, shows how cost
grows linearly with the number of vectors, and compares top-1 scores for answerable and
unanswerable questions to show why a similarity threshold is needed.

Run it with:
    uv run python modules/05-embeddings-vector-search/02-brute-force-search/main.py
"""

import statistics
import time
from collections import defaultdict
from collections.abc import Sequence

from common import exit_missing, run_main
from common.docs import QA, Passage, load_documents, load_golden_qa, split_passages
from common.llm import EmbeddingProvider, get_embedder
from common.utils import banner, show, step, table

try:
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "nlp")

TOP_K = 5
SCALING_SIZES = [1_000, 10_000, 50_000]


def embed_normalized(embedder: EmbeddingProvider, texts: Sequence[str]) -> np.ndarray:
    """(n, d) float32 matrix of unit-length rows, so that dot product == cosine similarity."""
    vectors = np.asarray(embedder.embed(list(texts)), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def search(matrix: np.ndarray, query: np.ndarray, k: int = TOP_K) -> tuple[np.ndarray, np.ndarray]:
    """Exact nearest-neighbor search. Returns (row indices, scores), best first.

    `matrix @ query` computes the cosine similarity with every stored vector at once:
    n dot products of d numbers each, so the cost is O(n·d) per query.
    """
    scores = matrix @ query
    k = min(k, len(scores))
    # argpartition moves the k largest scores to the front in O(n) without sorting the rest;
    # a full argsort would cost O(n log n). Then sort only those k.
    top = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
    top = top[np.argsort(-scores[top])]
    return top, scores[top]


def recall_at_k(
    ranked_docs: Sequence[Sequence[str]], relevant: Sequence[set[str]], k: int
) -> float:
    """Share of questions with at least one relevant document among the top k results.

    This is the "hit rate" form of recall used for RAG retrieval: one relevant passage in
    the context is usually enough to answer. A result counts as relevant when its document
    is in the question's source_docs.
    """
    hits = [
        any(doc in rel for doc in docs[:k]) for docs, rel in zip(ranked_docs, relevant, strict=True)
    ]
    return sum(hits) / len(hits) if hits else 0.0


def mrr(ranked_docs: Sequence[Sequence[str]], relevant: Sequence[set[str]]) -> float:
    """Mean reciprocal rank: average of 1 / (rank of the first relevant result), 0 if none.

    recall@k only asks "was it in the top k?"; MRR also rewards putting it first.
    """
    total = 0.0
    for docs, rel in zip(ranked_docs, relevant, strict=True):
        rank = next((i for i, doc in enumerate(docs, start=1) if doc in rel), None)
        total += 1 / rank if rank else 0.0
    return total / len(ranked_docs) if ranked_docs else 0.0


def ms_per_query(matrix: np.ndarray, queries: np.ndarray, repeats: int) -> float:
    """Median wall-clock time of one search(), in milliseconds."""
    times = []
    for i in range(repeats):
        start = time.perf_counter()
        search(matrix, queries[i % len(queries)])
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


def describe(passage: Passage, score: float, relevant: set[str]) -> list[object]:
    mark = "*" if passage.doc in relevant else " "
    return [f"{mark}{passage.doc}", passage.section[:24], f"{score:.3f}", passage.text[:80]]


def main(embedder: EmbeddingProvider | None = None) -> None:
    banner("05.02 Brute-force vector search")

    step(1, "Build the passage matrix")
    passages = split_passages(load_documents())
    embedder = embedder or get_embedder("sentence-transformers")
    start = time.perf_counter()
    matrix = embed_normalized(embedder, [p.text for p in passages])
    show("matrix shape (n, d)", matrix.shape)
    show("dtype / memory", f"{matrix.dtype} / {matrix.nbytes:,} bytes")
    show("embedding time", f"{(time.perf_counter() - start) * 1000:.0f} ms")

    step(2, "Embed the golden questions")
    golden: list[QA] = load_golden_qa()
    queries = embed_normalized(embedder, [q.question for q in golden])
    answerable = [i for i, q in enumerate(golden) if q.type != "unanswerable"]
    unanswerable = [i for i, q in enumerate(golden) if q.type == "unanswerable"]
    show("questions", len(golden))
    show("answerable / unanswerable", f"{len(answerable)} / {len(unanswerable)}")

    # Rank every passage for every question (cheap at this size) so MRR sees the full ranking.
    results = [search(matrix, q, k=len(passages)) for q in queries]
    ranked_docs = [[passages[i].doc for i in idx] for idx, _ in results]
    top1 = np.array([float(scores[0]) for _, scores in results])

    step(3, "Three example queries, top 3 passages (* = from a source document)")
    for i in (answerable[0], answerable[len(answerable) // 2], answerable[-1]):
        qa, (idx, scores) = golden[i], results[i]
        print(f"\n  Q: {qa.question}")
        print(f"  expected source: {', '.join(qa.source_docs)}")
        table(
            ["doc", "section", "score", "text"],
            [
                describe(passages[j], float(s), set(qa.source_docs))
                for j, s in zip(idx[:3], scores[:3], strict=True)
            ],
        )

    step(4, "Retrieval quality on the answerable golden questions")
    # Unanswerable questions have no source documents, so recall is undefined for them.
    docs_ok = [ranked_docs[i] for i in answerable]
    relevant = [set(golden[i].source_docs) for i in answerable]
    show("recall@1", f"{recall_at_k(docs_ok, relevant, 1):.3f}")
    show(f"recall@{TOP_K}", f"{recall_at_k(docs_ok, relevant, TOP_K):.3f}")
    show("MRR", f"{mrr(docs_ok, relevant):.3f}")
    by_type: dict[str, list[int]] = defaultdict(list)
    for i in answerable:
        by_type[golden[i].type].append(i)
    rows = []
    for qtype, members in sorted(by_type.items()):
        docs_t = [ranked_docs[i] for i in members]
        rel_t = [set(golden[i].source_docs) for i in members]
        rows.append(
            [
                qtype,
                len(members),
                f"{recall_at_k(docs_t, rel_t, 1):.2f}",
                f"{recall_at_k(docs_t, rel_t, TOP_K):.2f}",
                f"{mrr(docs_t, rel_t):.2f}",
            ]
        )
    table(["question type", "n", "recall@1", f"recall@{TOP_K}", "MRR"], rows)

    step(5, "Cost per query: O(n·d)")
    n, d = matrix.shape
    show(f"this corpus (n={n}, d={d})", f"{ms_per_query(matrix, queries, 200):.3f} ms per query")
    # Random unit vectors stand in for bigger corpora: the cost does not depend on the values.
    rng = np.random.default_rng(0)
    synthetic = rng.standard_normal((SCALING_SIZES[-1], d), dtype=np.float32)
    synthetic /= np.linalg.norm(synthetic, axis=1, keepdims=True)
    rows = []
    for size in SCALING_SIZES:
        per_query = ms_per_query(np.ascontiguousarray(synthetic[:size]), queries, 20)
        rows.append(
            [f"{size:,}", f"{size * d:,}", f"{per_query:.3f}", f"{size * d * 4 / 2**20:.1f}"]
        )
    table(["vectors", "multiply-adds per query", "ms per query", "MiB"], rows)
    print(
        "  10x the vectors -> ~10x the time. Past a few million vectors, use an ANN index (05.03)."
    )

    step(6, "Top-1 scores: answerable vs unanswerable questions")
    rows = []
    for label, members in [("answerable", answerable), ("unanswerable", unanswerable)]:
        scores = top1[members]
        rows.append(
            [
                label,
                len(members),
                f"{scores.mean():.3f}",
                f"{scores.min():.3f}",
                f"{scores.max():.3f}",
            ]
        )
    table(["questions", "n", "mean top-1", "min", "max"], rows)
    table(
        ["unanswerable question", "top-1 doc", "score"],
        [[golden[i].question[:52], ranked_docs[i][0], f"{top1[i]:.3f}"] for i in unanswerable],
    )
    # Search always returns *something*: the nearest passage exists even when nothing in the
    # corpus answers the question. A minimum-score threshold lets the app say "I don't know".
    if unanswerable:
        best_unanswerable = float(top1[unanswerable].max())
        below = int((top1[answerable] <= best_unanswerable).sum())
        show("threshold candidate", f"{best_unanswerable:.3f} (best unanswerable score)")
        show("answerable at or below it", f"{below} of {len(answerable)} would be rejected")
    print("  Scores overlap: a threshold trades refusals of good questions for fewer bad answers.")


if __name__ == "__main__":
    run_main(main)
