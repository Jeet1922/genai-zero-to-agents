"""06.04: Re-ranking: a fast retriever proposes candidates, a sharper model puts them in order.

Stage 1 is the dense index from Module 05: embed the question once and take the top 20 passages
by cosine similarity. Stage 2 re-scores only those 20 candidates: first with a from-scratch
re-ranker that needs no model (dense score plus a small bonus for question words found in the
passage), then with a cross-encoder (cross-encoder/ms-marco-MiniLM-L6-v2) that reads the
question and the passage together. Evaluates recall@1, recall@3, and MRR on the answerable
golden questions before and after re-ranking, times each stage per query, and prints two
questions where re-ranking moved the right passage up.

Run it with:
    uv run python modules/06-rag/04-reranking/main.py
"""

import re
import statistics
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Protocol

from common import SetupError, exit_missing, run_main
from common.docs import QA, Passage, load_documents, load_golden_qa, split_passages
from common.llm import EmbeddingProvider, get_embedder
from common.retrieval import DenseIndex, Hit
from common.utils import banner, show, step, table

try:
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "nlp")

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
K_CANDIDATES = 20  # stage 1 depth: re-ranking can only reorder what stage 1 found
OVERLAP_WEIGHT = 0.1  # from-scratch re-ranker: dense score + 0.1 x word-overlap fraction
SAMPLE_ID = "q09"  # "My pack went on sale a week after I bought it..."

# Words that carry no meaning for matching. Without this list, "the", "my", and "can" would
# give every passage a free overlap bonus.
_STOPWORD_LIST = """
    a about after all also am an and any are as at be been before being but by can could did
    do does doing for from get got had has have having how i if in into is it its just me
    more my no not now of on once only or other our out over own so some such than that the
    their them then there these they this those through to too under until up us very was we
    were what when where which while who why will with would you your yours
    """
STOPWORDS = frozenset(_STOPWORD_LIST.split())
WORD = re.compile(r"[a-z0-9]+")


class CrossEncoderLike(Protocol):
    """Anything that scores (query, passage) pairs: the real CrossEncoder, or a test fake."""

    def predict(self, pairs: list[tuple[str, str]], /) -> Sequence[float] | np.ndarray: ...


Scorer = Callable[[str, list[Hit]], list[float]]


# ---------------------------------------------------------------------------------------------
# Stage 2 scorers
# ---------------------------------------------------------------------------------------------
def content_words(text: str) -> set[str]:
    """Lowercase words minus stopwords: the words that say what a text is about."""
    return {w for w in WORD.findall(text.lower()) if w not in STOPWORDS}


def overlap_fraction(query: str, passage: str) -> float:
    """Share of the query's content words that also appear in the passage (0.0 to 1.0)."""
    wanted = content_words(query)
    return len(wanted & content_words(passage)) / len(wanted) if wanted else 0.0


def passage_text(passage: Passage) -> str:
    """What the re-rankers read: the section heading carries meaning ("Price matching")."""
    return f"{passage.section}: {passage.text}" if passage.section else passage.text


def overlap_scores(query: str, hits: list[Hit]) -> list[float]:
    """The from-scratch re-ranker. No model, no training, under a millisecond.

    It shows the two-stage shape with nothing hidden: stage 1 gives a score, stage 2 adds
    evidence that stage 1 could not see. A bi-encoder squeezes each passage into one vector
    BEFORE it ever sees the question, so exact words like "sale" or "difference" get blurred.
    Counting them back in is a crude second opinion.
    """
    return [
        hit.score + OVERLAP_WEIGHT * overlap_fraction(query, passage_text(hit.passage))
        for hit in hits
    ]


def cross_encoder_scorer(model: CrossEncoderLike) -> Scorer:
    """Stage 2 with a cross-encoder.

    A bi-encoder (stage 1) embeds query and passage SEPARATELY and compares two vectors, so
    passage vectors can be computed once and searched in milliseconds. A cross-encoder feeds
    "[CLS] query [SEP] passage [SEP]" through the transformer TOGETHER: every query token can
    attend to every passage token, so it notices that "the difference back" matches "refund
    the difference" and that a passage about the price-match exclusions answers a different
    question. The price: one full forward pass per (query, passage) pair, at query time, with
    nothing precomputable. That is why it only ever sees the top 20, never the whole corpus.
    """

    def score(query: str, hits: list[Hit]) -> list[float]:
        pairs = [(query, passage_text(hit.passage)) for hit in hits]
        # One batched call for all 20 pairs; the model returns one relevance score per pair.
        return [float(s) for s in model.predict(pairs)]

    return score


def rerank(hits: Sequence[Hit], scores: Sequence[float]) -> list[Hit]:
    """Candidates sorted by the new score, best first. Stable: ties keep the stage 1 order."""
    if len(hits) != len(scores):
        raise ValueError(f"{len(hits)} candidates but {len(scores)} scores")
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    return [hits[i] for i in order]


def load_cross_encoder(model_name: str = CROSS_ENCODER_MODEL) -> CrossEncoderLike:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        exit_missing(exc, "nlp")
    try:
        return CrossEncoder(model_name)
    except OSError as exc:  # no network on first run, or the Hub is unreachable
        raise SetupError(
            problem=f"Could not load the cross-encoder '{model_name}' ({exc}).",
            fix="Connect to the internet once so the model (about 90 MB) downloads to the "
            "Hugging Face cache, then run the lesson again.",
        ) from exc


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Metrics:
    recall_at_1: float
    recall_at_3: float
    mrr: float


def first_relevant_rank(docs: Sequence[str], relevant: Collection[str]) -> int | None:
    """1-based rank of the first passage from a source document, None if none is retrieved."""
    for rank, doc in enumerate(docs, start=1):
        if doc in relevant:
            return rank
    return None


def evaluate(ranks: Sequence[int | None]) -> Metrics:
    if not ranks:
        return Metrics(0.0, 0.0, 0.0)
    return Metrics(
        recall_at_1=sum(r == 1 for r in ranks) / len(ranks),
        recall_at_3=sum(r is not None and r <= 3 for r in ranks) / len(ranks),
        mrr=sum(1.0 / r for r in ranks if r) / len(ranks),
    )


def fmt_rank(rank: int | None) -> str:
    return str(rank) if rank else f">{K_CANDIDATES}"


def short(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def main(
    embedder: EmbeddingProvider | None = None, cross_encoder: CrossEncoderLike | None = None
) -> None:
    banner("06.04 Re-ranking: two-stage retrieval with a cross-encoder")

    step(1, f"Stage 1: a dense index that returns the top {K_CANDIDATES} candidates")
    passages = split_passages(load_documents())
    embedder = embedder or get_embedder("sentence-transformers")
    start = time.perf_counter()
    index = DenseIndex(embedder, passages)
    show("passages", len(passages))
    show("embedder", getattr(embedder, "model", embedder.name))
    show("index build", f"{ms_since(start):.0f} ms (once, offline)")

    step(2, "Stage 2: load the cross-encoder")
    start = time.perf_counter()
    model = cross_encoder or load_cross_encoder()
    show("re-ranker", CROSS_ENCODER_MODEL if cross_encoder is None else type(model).__name__)
    show("load time", f"{ms_since(start):.0f} ms")
    # The first forward pass pays one-time costs (allocations, lazy init). Keep it out of
    # the per-query timings below.
    model.predict([("warm-up", "warm-up")])

    scorers: dict[str, Scorer] = {
        "dense + word overlap": overlap_scores,
        "dense + cross-encoder": cross_encoder_scorer(model),
    }

    golden = load_golden_qa()
    sample = next(qa for qa in golden if qa.id == SAMPLE_ID)

    step(3, f'One question, both stages: "{sample.question}"')
    hits = index.search(sample.question, K_CANDIDATES)
    ce_scores = scorers["dense + cross-encoder"](sample.question, hits)
    stage1_rank = {hit.passage.id: rank for rank, hit in enumerate(hits, start=1)}
    score_of = {hit.passage.id: s for hit, s in zip(hits, ce_scores, strict=True)}
    print(f"  Right answer lives in: {', '.join(sample.source_docs)}")
    print("\n  Stage 1 (cosine similarity, top 5 of 20):")
    table(
        ["rank", "passage id", "cosine", "text"],
        [
            [r, h.passage.id, f"{h.score:.3f}", short(h.passage.text, 46)]
            for r, h in enumerate(hits[:5], start=1)
        ],
    )
    print("\n  Stage 2 (cross-encoder score on the same 20, top 5):")
    table(
        ["new rank", "old rank", "passage id", "CE score", "text"],
        [
            [
                r,
                stage1_rank[h.passage.id],
                h.passage.id,
                f"{score_of[h.passage.id]:.2f}",
                short(h.passage.text, 38),
            ]
            for r, h in enumerate(rerank(hits, ce_scores)[:5], start=1)
        ],
    )
    print("  CE scores are relevance logits (higher = more relevant); only their order matters.")

    step(4, f"A re-ranker from scratch: dense score + {OVERLAP_WEIGHT} x word overlap")
    query_words = sorted(content_words(sample.question))
    show("question content words", query_words)
    rows = []
    for hit in hits[:3]:
        found = sorted(set(query_words) & content_words(passage_text(hit.passage)))
        fraction = overlap_fraction(sample.question, passage_text(hit.passage))
        rows.append(
            [
                hit.passage.id,
                f"{hit.score:.3f}",
                f"{fraction:.2f}",
                f"{hit.score + OVERLAP_WEIGHT * fraction:.3f}",
                ", ".join(found) or "-",
            ]
        )
    table(["passage id", "dense", "overlap", "new score", "words found"], rows)
    print("  The bonus is at most 0.1, so it only reorders passages whose cosines are close.")

    eval_set = [qa for qa in golden if qa.type != "unanswerable"]
    step(5, f"Evaluate on the golden set ({len(eval_set)} answerable questions)")
    methods = ["dense only (stage 1)", *scorers]
    ranks: dict[str, dict[str, int | None]] = {m: {} for m in methods}
    top_doc: dict[str, dict[str, Passage]] = {m: {} for m in methods}
    latency: dict[str, list[float]] = {m: [] for m in methods}
    for qa in eval_set:
        start = time.perf_counter()
        hits = index.search(qa.question, K_CANDIDATES)
        latency["dense only (stage 1)"].append(ms_since(start))
        orderings = {"dense only (stage 1)": hits}
        for name, scorer in scorers.items():
            start = time.perf_counter()
            orderings[name] = rerank(hits, scorer(qa.question, hits))
            latency[name].append(ms_since(start))
        for name, ordered in orderings.items():
            ranks[name][qa.id] = first_relevant_rank(
                [h.passage.doc for h in ordered], qa.source_docs
            )
            top_doc[name][qa.id] = ordered[0].passage
    # hit = a passage from one of the question's source documents.
    rows = []
    for name in methods:
        m = evaluate(list(ranks[name].values()))
        rows.append([name, f"{m.recall_at_1:.0%}", f"{m.recall_at_3:.0%}", f"{m.mrr:.3f}"])
    table(["method", "recall@1", "recall@3", f"MRR@{K_CANDIDATES}"], rows)
    ceiling = sum(r is not None for r in ranks["dense only (stage 1)"].values()) / len(eval_set)
    show(f"ceiling (recall@{K_CANDIDATES})", f"{ceiling:.0%}")
    print("  No re-ranker can beat the ceiling: it reorders stage 1's candidates, it never")
    print("  finds new ones. A deeper stage 1 raises the ceiling and the stage 2 cost.")

    step(6, "Latency per query, per stage")
    stage_label = {
        "dense only (stage 1)": "stage 1: embed query + search",
        "dense + word overlap": "stage 2: word overlap",
        "dense + cross-encoder": "stage 2: cross-encoder",
    }
    rows = []
    for name in methods:
        times = latency[name]
        rows.append(
            [
                stage_label[name],
                f"{statistics.mean(times):.1f}",
                f"{statistics.median(times):.1f}",
                f"{max(times):.1f}",
            ]
        )
    table(["stage", "mean ms", "median ms", "max ms"], rows)
    show("cross-encoder pairs scored", f"{len(eval_set) * K_CANDIDATES} ({K_CANDIDATES}/query)")
    print("  Stage 1 cost barely grows with corpus size; stage 2 grows with candidate count.")

    step(7, "Where the cross-encoder moved the right passage up")
    before, after = ranks["dense only (stage 1)"], ranks["dense + cross-encoder"]
    moved = {"moved up": 0, "unchanged": 0, "moved down": 0}
    gains: list[tuple[int, QA]] = []
    for qa in eval_set:
        old_rank, new_rank = before[qa.id], after[qa.id]
        if old_rank is None or new_rank is None or old_rank == new_rank:
            moved["unchanged"] += 1  # same rank, or no right passage in the 20 at all
        elif new_rank < old_rank:
            moved["moved up"] += 1
            gains.append((old_rank - new_rank, qa))
        else:
            moved["moved down"] += 1
    table(["first right passage", "questions"], [[k, v] for k, v in moved.items()])
    gains.sort(key=lambda g: (-g[0], g[1].id))
    if not gains:
        print("  none in this run: the cross-encoder never improved the first right passage.")
    for _, qa in gains[:2]:
        print(f"\n  {qa.id} ({qa.type}): {qa.question}")
        print(
            f"    first right passage: rank {fmt_rank(before[qa.id])} before -> "
            f"rank {fmt_rank(after[qa.id])} after re-ranking"
        )
        old, new = top_doc["dense only (stage 1)"][qa.id], top_doc["dense + cross-encoder"][qa.id]
        print(f"    top passage before: {old.id}  {short(old.text, 50)}")
        print(f"    top passage after:  {new.id}  {short(new.text, 50)}")


if __name__ == "__main__":
    run_main(main)
