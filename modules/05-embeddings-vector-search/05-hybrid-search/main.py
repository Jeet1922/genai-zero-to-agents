"""05.05: Hybrid search: BM25 keyword scoring, dense vectors, and reciprocal rank fusion.

Implements BM25 from scratch over the company passages (with an inverted index) and checks its
rankings against the rank_bm25 library. Runs dense retrieval with an embedding model, fuses the
two rankings with reciprocal rank fusion (RRF) written by hand, and evaluates all three on the
golden question set: recall@1, recall@5, and MRR, overall and per question type. Then it picks,
automatically, the questions where keywords win (exact product codes) and where vectors win
(paraphrases), and compares RRF with weighted score fusion at three blend weights.

Run it with:
    uv run python modules/05-embeddings-vector-search/05-hybrid-search/main.py
"""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from common import exit_missing, run_main
from common.docs import QA, Passage, load_documents, load_golden_qa, split_passages
from common.llm import EmbeddingProvider, get_embedder
from common.utils import banner, show, step, table

try:
    import numpy as np
    from rank_bm25 import BM25Okapi
except ImportError as exc:
    exit_missing(exc, "vector")

K1 = 1.5  # term-frequency saturation: higher = repeated words keep adding score for longer
B = 0.75  # length normalization: 0 = ignore passage length, 1 = fully normalize by it
RRF_K = 60  # the constant from the original RRF paper; damps the gap between rank 1 and rank 2
FUSION_DEPTH = 50  # how many candidates each retriever contributes to the fusion
EVAL_CUTOFF = 10  # MRR@10: a relevant passage below rank 10 counts as not found
SAMPLE_QUERY = "Are HP-TENT-2P poles covered by the warranty?"

# Extra questions that hinge on an exact product code. They are NOT part of the golden set
# metrics; they get their own row in the per-type table so you can see the keyword effect.
EXACT_TERM_PROBES = [
    ("How much does the HP-TENT-2P-FP weigh?", ["spec-sheet-ridgeline-2p-tent.html"]),
    ("What does a pair of HP-POLE-TIP cost?", ["spec-sheet-alpine-trekking-poles.html"]),
    ("Can I return an opened HP-FILT-CAS-R?", ["care-guide-water-filter.md"]),
    ("Warranty period for HP-BASE-PMR", ["warranty-policy.md", "care-guide-merino.html"]),
    ("What is the response time for a SEV4?", ["it-incident-response-runbook.md"]),
]

TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric words. Hyphenated codes stay whole: "HP-TENT-2P" -> "hp-tent-2p".

    Keeping SKUs as one token is what lets BM25 match them exactly: split into "hp", "tent",
    "2p", the code would dissolve into words that appear in dozens of passages.
    """
    return TOKEN.findall(text.lower())


def index_text(passage: Passage) -> str:
    """Both retrievers see the same text: heading plus paragraph."""
    return f"{passage.section}\n{passage.text}" if passage.section else passage.text


# ---------------------------------------------------------------------------------------------
# BM25 from scratch
# ---------------------------------------------------------------------------------------------
class BM25:
    """Okapi BM25.

    score(q, d) = sum over query terms t of
        idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * len(d) / avg_len))

    idf(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)   (always > 0, the Lucene variant)

    - tf: how often t occurs in d. The fraction saturates: the 10th "refund" adds far less
      than the 1st. k1 sets how fast.
    - len(d) / avg_len: a long passage mentions everything a little; b discounts that.
    - idf: rare terms (a SKU in 2 passages) weigh much more than common ones ("the", "order").
    """

    def __init__(self, docs_tokens: Sequence[Sequence[str]], k1: float = K1, b: float = B) -> None:
        self.k1, self.b = k1, b
        self.n_docs = len(docs_tokens)
        self.doc_len = np.array([len(tokens) for tokens in docs_tokens], dtype=float)
        self.avg_len = float(self.doc_len.mean()) if self.n_docs else 0.0
        # Inverted index: term -> [(passage index, term count)]. This is the core data structure
        # of every search engine: a query only touches the passages that contain its terms.
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, tokens in enumerate(docs_tokens):
            for term, count in Counter(tokens).items():
                self.postings[term].append((i, count))

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, []))
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs)
        for term in query_tokens:  # a repeated query word counts each time, like rank_bm25
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for i, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores


# ---------------------------------------------------------------------------------------------
# Dense retrieval and fusion
# ---------------------------------------------------------------------------------------------
def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def ranking(scores: np.ndarray, ids: Sequence[str]) -> list[str]:
    """Passage ids, best score first (stable: equal scores keep corpus order)."""
    return [ids[i] for i in np.argsort(-scores, kind="stable")]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """RRF: score(d) = sum over rankings of 1 / (k + rank of d), rank starting at 1.

    Only ranks are used, never raw scores, so BM25's unbounded scores and cosine's [-1, 1]
    never need to be put on a common scale. A passage that is decent in BOTH lists beats one
    that is top in one list and absent from the other.
    """
    fused: dict[str, float] = defaultdict(float)
    for ranked in rankings:
        for rank, doc_id in enumerate(ranked, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def min_max(scores: np.ndarray) -> np.ndarray:
    low, high = float(scores.min()), float(scores.max())
    return np.zeros_like(scores) if high == low else (scores - low) / (high - low)


def weighted_fusion(bm25: np.ndarray, dense: np.ndarray, alpha: float) -> np.ndarray:
    """alpha * dense + (1 - alpha) * keyword, after scaling each to [0, 1] for this query.

    Min-max depends on the best and worst score of each query, so one outlier score squashes
    everything else; and the right alpha differs per corpus and per embedding model.
    """
    return alpha * min_max(dense) + (1 - alpha) * min_max(bm25)


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Metrics:
    recall_at_1: float
    recall_at_5: float
    mrr: float


def first_relevant_rank(ranked: Sequence[str], qa: QA, doc_of: dict[str, str]) -> int | None:
    """1-based rank of the first passage whose document is a source of the answer."""
    for rank, doc_id in enumerate(ranked[:EVAL_CUTOFF], start=1):
        if doc_of[doc_id] in qa.source_docs:
            return rank
    return None


def reciprocal_rank(ranked: Sequence[str], qa: QA, doc_of: dict[str, str]) -> float:
    rank = first_relevant_rank(ranked, qa, doc_of)
    return 1.0 / rank if rank else 0.0


def evaluate(rankings: dict[str, list[str]], qas: Sequence[QA], doc_of: dict[str, str]) -> Metrics:
    if not qas:
        return Metrics(0.0, 0.0, 0.0)
    ranks = [first_relevant_rank(rankings[qa.id], qa, doc_of) for qa in qas]
    return Metrics(
        recall_at_1=sum(r == 1 for r in ranks) / len(ranks),
        recall_at_5=sum(r is not None and r <= 5 for r in ranks) / len(ranks),
        mrr=sum(1.0 / r for r in ranks if r) / len(ranks),
    )


def fmt_rank(rank: int | None) -> str:
    return str(rank) if rank else f">{EVAL_CUTOFF}"


def short(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def main(embedder: EmbeddingProvider | None = None) -> None:
    banner("05.05 Hybrid search: BM25 + dense vectors + reciprocal rank fusion")

    step(1, "Load and tokenize the passages")
    passages = split_passages(load_documents())
    ids = [p.id for p in passages]
    doc_of = {p.id: p.doc for p in passages}
    text_of = {p.id: p.text for p in passages}
    docs_tokens = [tokenize(index_text(p)) for p in passages]
    show("passages", len(passages))
    show("vocabulary", f"{len({t for tokens in docs_tokens for t in tokens}):,} distinct tokens")
    show("tokenize(sample query)", tokenize(SAMPLE_QUERY))

    step(2, f"BM25 from scratch (k1={K1}, b={B})")
    bm25 = BM25(docs_tokens)
    show("average passage length", f"{bm25.avg_len:.1f} tokens")
    table(
        ["term", "passages containing it", "idf"],
        [
            [t, len(bm25.postings.get(t, [])), f"{bm25.idf(t):.2f}"]
            for t in ["the", "warranty", "poles", "hp-tent-2p"]
        ],
    )
    sample_bm25 = bm25.scores(tokenize(SAMPLE_QUERY))
    print(f'\n  "{SAMPLE_QUERY}"')
    table(
        ["rank", "passage id", "BM25", "text"],
        [
            [r, pid, f"{sample_bm25[ids.index(pid)]:.2f}", short(text_of[pid], 44)]
            for r, pid in enumerate(ranking(sample_bm25, ids)[:3], 1)
        ],
    )

    golden = load_golden_qa()
    # Unanswerable questions have no source passage, so "did we retrieve it?" has no answer.
    eval_set = [qa for qa in golden if qa.type != "unanswerable"]
    probes = [
        QA(f"p{i}", question, "", docs, "", "exact_term (probe)")
        for i, (question, docs) in enumerate(EXACT_TERM_PROBES, 1)
    ]
    pool = eval_set + probes
    query_tokens = {qa.id: tokenize(qa.question) for qa in pool}
    bm25_scores = {qa.id: bm25.scores(query_tokens[qa.id]) for qa in pool}

    step(3, "Check against the rank_bm25 library")
    library = BM25Okapi(docs_tokens, k1=K1, b=B)
    overlaps, same_top1 = [], 0
    for qa in eval_set:
        ours = ranking(bm25_scores[qa.id], ids)[:5]
        theirs = ranking(np.asarray(library.get_scores(query_tokens[qa.id])), ids)[:5]
        overlaps.append(len(set(ours) & set(theirs)) / 5)
        same_top1 += ours[0] == theirs[0]
    show("questions compared", len(eval_set))
    show("same top-1 passage", f"{same_top1}/{len(eval_set)}")
    show("average top-5 overlap", f"{sum(overlaps) / len(overlaps):.0%}")
    show("identical top-5 sets", f"{sum(o == 1.0 for o in overlaps)}/{len(eval_set)}")
    # The libraries disagree slightly on purpose: BM25Okapi uses idf = ln((N-df+0.5)/(df+0.5)),
    # which goes NEGATIVE for terms in more than half the passages, and replaces those with
    # epsilon * average idf. Our "+1" variant (used by Lucene-based engines) never goes negative.
    lib_idf = getattr(library, "idf", {})
    table(
        ["term", "our idf", "rank_bm25 idf"],
        [
            [t, f"{bm25.idf(t):.2f}", f"{lib_idf[t]:.2f}" if t in lib_idf else "n/a"]
            for t in ["the", "return", "hp-tent-2p"]
        ],
    )

    step(4, "Dense retrieval: one matrix multiply")
    embedder = embedder or get_embedder("sentence-transformers")
    show("embedder", getattr(embedder, "model", embedder.name))
    matrix = normalize_rows(np.array(embedder.embed([index_text(p) for p in passages])))
    queries = normalize_rows(np.array(embedder.embed([qa.question for qa in pool])))
    # Unit-length rows: (passages x dim) @ (dim,) = cosine similarity with every passage at once.
    dense_scores = {qa.id: matrix @ q for qa, q in zip(pool, queries, strict=True)}
    sample_dense = matrix @ normalize_rows(np.array(embedder.embed([SAMPLE_QUERY])))[0]
    show("matrix shape", matrix.shape)
    table(
        ["rank", "passage id", "cosine", "text"],
        [
            [r, pid, f"{sample_dense[ids.index(pid)]:.3f}", short(text_of[pid], 44)]
            for r, pid in enumerate(ranking(sample_dense, ids)[:3], 1)
        ],
    )

    step(5, f"Reciprocal rank fusion by hand (k={RRF_K}, top {FUSION_DEPTH} from each)")
    sample_keyword = ranking(sample_bm25, ids)[:FUSION_DEPTH]
    sample_vector = ranking(sample_dense, ids)[:FUSION_DEPTH]
    rows = []
    for pid, score in reciprocal_rank_fusion([sample_keyword, sample_vector])[:5]:
        kr = sample_keyword.index(pid) + 1 if pid in sample_keyword else None
        vr = sample_vector.index(pid) + 1 if pid in sample_vector else None
        rows.append([pid, kr or "-", vr or "-", f"{score:.4f}"])
    table(["passage id", "BM25 rank", "dense rank", "RRF score"], rows)
    print(f"  Rank 1 in one list alone = 1/{RRF_K + 1} = {1 / (RRF_K + 1):.4f};")
    print(f"  rank 3 in both lists     = 2/{RRF_K + 3} = {2 / (RRF_K + 3):.4f}: agreement wins.")

    def rrf_ranking(qid: str) -> list[str]:
        keyword = ranking(bm25_scores[qid], ids)[:FUSION_DEPTH]
        vector = ranking(dense_scores[qid], ids)[:FUSION_DEPTH]
        return [pid for pid, _ in reciprocal_rank_fusion([keyword, vector])]

    methods: dict[str, Callable[[str], list[str]]] = {
        "BM25": lambda qid: ranking(bm25_scores[qid], ids),
        "dense": lambda qid: ranking(dense_scores[qid], ids),
        "hybrid (RRF)": rrf_ranking,
    }
    rankings = {name: {qa.id: fn(qa.id) for qa in pool} for name, fn in methods.items()}

    step(6, f"Evaluate on the golden set ({len(eval_set)} answerable questions)")
    # hit = a retrieved passage comes from one of the question's source documents.
    rows = []
    for name in methods:
        m = evaluate(rankings[name], eval_set, doc_of)
        rows.append([name, f"{m.recall_at_1:.0%}", f"{m.recall_at_5:.0%}", f"{m.mrr:.3f}"])
    table(["method", "recall@1", "recall@5", f"MRR@{EVAL_CUTOFF}"], rows)

    step(7, "Per question type (recall@5 / MRR)")
    by_type: dict[str, list[QA]] = defaultdict(list)
    for qa in pool:
        by_type[qa.type].append(qa)
    rows = []
    for qtype, qas in by_type.items():
        cells = []
        for name in methods:
            m = evaluate(rankings[name], qas, doc_of)
            cells.append(f"{m.recall_at_5:.0%} / {m.mrr:.2f}")
        rows.append([qtype, len(qas), *cells])
    table(["type", "n", *methods], rows)
    print("  (The probe row is not part of the golden-set numbers above.)")

    step(8, "Where each retriever wins (chosen by comparing reciprocal ranks)")
    gaps = [
        (
            reciprocal_rank(rankings["BM25"][qa.id], qa, doc_of)
            - reciprocal_rank(rankings["dense"][qa.id], qa, doc_of),
            qa,
        )
        for qa in pool
    ]
    bm25_wins = [qa for gap, qa in sorted(gaps, key=lambda g: -g[0]) if gap > 0][:2]
    dense_wins = [qa for gap, qa in sorted(gaps, key=lambda g: g[0]) if gap < 0][:2]
    for label, chosen in [("BM25 wins", bm25_wins), ("dense wins", dense_wins)]:
        print(f"\n  {label}:")
        if not chosen:
            print("    none in this run: neither retriever beat the other on any question.")
        for qa in chosen:
            kr = first_relevant_rank(rankings["BM25"][qa.id], qa, doc_of)
            dr = first_relevant_rank(rankings["dense"][qa.id], qa, doc_of)
            print(f"    {qa.id} ({qa.type}): {qa.question}")
            print(f"      first right passage: BM25 rank {fmt_rank(kr)}, dense rank {fmt_rank(dr)}")
            top = rankings["BM25"][qa.id][0]
            shared = set(query_tokens[qa.id]) & set(tokenize(index_text(passages[ids.index(top)])))
            rare = sorted(shared, key=bm25.idf, reverse=True)[:3]
            print(f"      BM25 top passage {top} shares its rarest terms: {rare}")
    print("\n  Keywords win on exact strings (codes, names, numbers); vectors win when the")
    print("  question and the passage say the same thing in different words.")

    step(9, "Weighted score fusion vs. RRF")
    rows = []
    for alpha in (0.3, 0.5, 0.7):
        blended = {
            qa.id: ranking(weighted_fusion(bm25_scores[qa.id], dense_scores[qa.id], alpha), ids)
            for qa in eval_set
        }
        m = evaluate(blended, eval_set, doc_of)
        rows.append(
            [
                f"weighted, alpha={alpha} (dense share)",
                f"{m.recall_at_1:.0%}",
                f"{m.recall_at_5:.0%}",
                f"{m.mrr:.3f}",
            ]
        )
    m = evaluate(rankings["hybrid (RRF)"], eval_set, doc_of)
    rows.append(
        [
            f"RRF, k={RRF_K} (no weight to tune)",
            f"{m.recall_at_1:.0%}",
            f"{m.recall_at_5:.0%}",
            f"{m.mrr:.3f}",
        ]
    )
    table(["fusion", "recall@1", "recall@5", f"MRR@{EVAL_CUTOFF}"], rows)
    print(
        "  Weighted fusion can beat RRF once alpha is tuned on YOUR data; RRF is the safe default."
    )


if __name__ == "__main__":
    run_main(main)
