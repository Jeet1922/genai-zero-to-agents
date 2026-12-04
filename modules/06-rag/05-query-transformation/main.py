"""06.05: Query transformation: let the LLM rework the question before you search.

Customers ask "When will the money be back on my card?"; the policy says "the refund is issued
to the original payment method". This lesson compares four ways to search with such a question,
on up to 20 answerable golden questions (all question types included):

  (a) original   the question as typed
  (b) rewrite    the LLM rewrites it as a precise search query in policy terms
  (c) multi      the LLM writes 3 alternative phrasings; search with each (and the original)
                 and fuse the rankings with reciprocal rank fusion (RRF, k=60)
  (d) HyDE       the LLM writes a short hypothetical policy passage that would answer it;
                 search with the embedding of that passage instead of the question

It reports recall@1, recall@5, and MRR per method, plus LLM calls and extra latency per query,
and prints two examples with the rewritten query, the phrasings, and the HyDE passage.

Run it with:
    uv run python modules/06-rag/05-query-transformation/main.py
"""

import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from common import run_main
from common.docs import QA, load_documents, load_golden_qa, split_passages
from common.llm import EmbeddingProvider, LLMProvider, Message, get_embedder, get_provider
from common.retrieval import DenseIndex
from common.utils import banner, show, step, table

RRF_K = 60  # from the original RRF paper; damps the gap between rank 1 and rank 2
DEPTH = 20  # passages retrieved per query before fusion/evaluation
EVAL_CUTOFF = 10  # MRR@10: a right passage below rank 10 counts as not found
N_PHRASINGS = 3
METHODS = ["original", "rewrite", "multi-query (RRF)", "HyDE"]

# Each prompt asks for a short reply and every call caps max_tokens: the cost of query
# transformation is paid on EVERY search, before the user sees anything.
REWRITE_PROMPT = (
    "Rewrite this customer question as a precise search query using policy terms; "
    "reply with only the query.\n\nQuestion: {question}"
)
MULTI_PROMPT = (
    "Write {n} different ways to ask the customer question below, using different words for "
    "its key terms (the kind of words a company policy would use). Reply with exactly {n} "
    "lines, one question per line, and nothing else.\n\nQuestion: {question}"
)
HYDE_PROMPT = (
    "Write a short passage (2 to 3 sentences) from a company policy document that answers the "
    "customer question below. Write it as the policy itself, in a formal tone, with plausible "
    "specific details. Reply with only the passage.\n\nQuestion: {question}"
)
MAX_TOKENS = {"rewrite": 40, "multi-query (RRF)": 100, "HyDE": 110}

_BULLET = re.compile(r"^\s*(?:[-*•]+\s*|\(?\d+[.):]\s+)")  # "- ", "* ", "1. ", "2) ", "(3) "
_QUOTES = "\"'“”‘’`"
_LABEL = re.compile(r"^(?:search\s+)?query\s*:\s*", re.IGNORECASE)


# ---------------------------------------------------------------------------------------------
# Parsing LLM replies
# ---------------------------------------------------------------------------------------------
def parse_lines(reply: str, max_items: int) -> list[str]:
    """Turn a "one per line" reply into clean, distinct items.

    Small models decorate lists however they like: "1. ...", "- ...", quotes around each line,
    a "Here are 3 phrasings:" header. Treat the reply like any untrusted upstream payload:
    normalize, drop what is not data, deduplicate, and cap the count you asked for.
    """
    items: list[str] = []
    seen: set[str] = set()
    for line in reply.splitlines():
        line = _BULLET.sub("", line.strip()).strip().strip(_QUOTES).strip()
        if not line or line.endswith(":"):  # empty, or a header like "Here are 3 phrasings:"
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        items.append(line)
        if len(items) == max_items:
            break
    return items


def clean_query(reply: str, fallback: str) -> str:
    """First usable line of a rewrite, without a "Search query:" label. Falls back to the
    original question if the model returned nothing usable."""
    lines = parse_lines(_LABEL.sub("", reply.strip()), 1)
    return _LABEL.sub("", lines[0]).strip(_QUOTES).strip() if lines else fallback


# ---------------------------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------------------------
def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(id) = sum over rankings of 1 / (k + rank), rank from 1.

    Multi-query gives several rankings of the same corpus. RRF rewards passages that show up
    near the top for MANY phrasings: one odd phrasing that drags in an irrelevant passage at
    rank 1 adds 1/61, while a passage at rank 3 for all four queries adds 4/63.
    Duplicates inside one ranking count once, at their best position.
    """
    fused: dict[str, float] = defaultdict(float)
    for ranked in rankings:
        seen: set[str] = set()
        for rank, item in enumerate(ranked, start=1):
            if item not in seen:
                seen.add(item)
                fused[item] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


# ---------------------------------------------------------------------------------------------
# The four methods
# ---------------------------------------------------------------------------------------------
@dataclass
class Stats:
    """Cost bookkeeping for one method across all questions."""

    llm_calls: int = 0
    llm_ms: float = 0.0
    total_ms: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class Outcome:
    ranking: list[str]  # passage ids, best first
    queries: list[str]  # what was actually embedded and searched


class Transformer:
    """Runs the four methods for one question and records their cost."""

    def __init__(self, llm: LLMProvider, index: DenseIndex) -> None:
        self.llm, self.index = llm, index
        self.stats = {name: Stats() for name in METHODS}

    def ask(self, method: str, prompt: str) -> str:
        start = time.perf_counter()
        # temperature=0: the same question gets the same rewrite, so results are repeatable.
        reply = self.llm.chat(
            [Message.user(prompt)], temperature=0, max_tokens=MAX_TOKENS[method]
        ).content
        self.stats[method].llm_calls += 1
        self.stats[method].llm_ms += (time.perf_counter() - start) * 1000
        return reply

    def search(self, query: str) -> list[str]:
        return [hit.passage.id for hit in self.index.search(query, DEPTH)]

    def original(self, question: str) -> Outcome:
        return Outcome(self.search(question), [question])

    def rewrite(self, question: str) -> Outcome:
        # Rewriting bridges the vocabulary gap: "money back on my card" -> "refund to
        # original payment method timeline". The risk: a bad rewrite REPLACES the question,
        # so a wrong guess about intent loses information the original had.
        query = clean_query(self.ask("rewrite", REWRITE_PROMPT.format(question=question)), question)
        return Outcome(self.search(query), [query])

    def multi_query(self, question: str) -> Outcome:
        # Multi-query hedges instead of betting on one rewrite: the original question stays in
        # the pool, so the fused ranking rarely ends up much worse than the original alone.
        reply = self.ask("multi-query (RRF)", MULTI_PROMPT.format(n=N_PHRASINGS, question=question))
        phrasings = parse_lines(reply, N_PHRASINGS)
        queries = [question, *(p for p in phrasings if p.lower() != question.lower())]
        fused = rrf([self.search(q) for q in queries])
        return Outcome([pid for pid, _ in fused], queries)

    def hyde(self, question: str) -> Outcome:
        # HyDE (Hypothetical Document Embeddings) searches answer-to-answer instead of
        # question-to-answer. A question and its answer look different ("How long...?" vs.
        # "Items can be returned within..."), but a made-up answer looks like the real one:
        # same register, same policy vocabulary. Its facts may be wrong; it is only used as a
        # search key and never shown to the customer.
        passage = " ".join(self.ask("HyDE", HYDE_PROMPT.format(question=question)).split())
        query = passage or question
        return Outcome(self.search(query), [query])

    def run(self, method: str, question: str) -> Outcome:
        fn: Callable[[str], Outcome] = {
            "original": self.original,
            "rewrite": self.rewrite,
            "multi-query (RRF)": self.multi_query,
            "HyDE": self.hyde,
        }[method]
        start = time.perf_counter()
        outcome = fn(question)
        self.stats[method].total_ms.append((time.perf_counter() - start) * 1000)
        return outcome


# ---------------------------------------------------------------------------------------------
# Question selection and evaluation
# ---------------------------------------------------------------------------------------------
def select_questions(golden: Sequence[QA], limit: int) -> list[QA]:
    """Up to `limit` answerable questions, round-robin across types, in golden-file order.

    Deterministic (no randomness) and every type is represented even when `limit` is small:
    lookup, table, multi_doc, conflict, lookup, table, ...
    """
    by_type: dict[str, list[QA]] = defaultdict(list)
    for qa in golden:
        if qa.type != "unanswerable":
            by_type[qa.type].append(qa)
    chosen: list[QA] = []
    queues = [list(qas) for qas in by_type.values()]
    while len(chosen) < limit and any(queues):
        for queue in queues:
            if queue and len(chosen) < limit:
                chosen.append(queue.pop(0))
    order = {qa.id: i for i, qa in enumerate(golden)}
    return sorted(chosen, key=lambda qa: order[qa.id])


def first_relevant_rank(ranking: Sequence[str], qa: QA, doc_of: dict[str, str]) -> int | None:
    for rank, pid in enumerate(ranking[:EVAL_CUTOFF], start=1):
        if doc_of[pid] in qa.source_docs:
            return rank
    return None


def metrics(ranks: Sequence[int | None]) -> tuple[float, float, float]:
    """(recall@1, recall@5, MRR@10)."""
    n = len(ranks) or 1
    return (
        sum(r == 1 for r in ranks) / n,
        sum(r is not None and r <= 5 for r in ranks) / n,
        sum(1.0 / r for r in ranks if r) / n,
    )


def fmt_rank(rank: int | None) -> str:
    return str(rank) if rank else f">{EVAL_CUTOFF}"


def short(text: str, width: int = 66) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def main(
    provider: LLMProvider | None = None,
    embedder: EmbeddingProvider | None = None,
    limit: int = 20,
) -> None:
    banner("06.05 Query transformation: rewrite, multi-query + RRF, HyDE")
    llm = provider or get_provider()

    step(1, "Index the passages and pick the questions")
    passages = split_passages(load_documents())
    doc_of = {p.id: p.doc for p in passages}
    embedder = embedder or get_embedder("sentence-transformers")
    index = DenseIndex(embedder, passages)
    questions = select_questions(load_golden_qa(), limit)
    type_counts: dict[str, int] = defaultdict(int)
    for qa in questions:
        type_counts[qa.type] += 1
    show("passages", len(passages))
    show("embedder", getattr(embedder, "model", embedder.name))
    show("chat model", f"{llm.name} / {llm.model}")
    show("questions", f"{len(questions)}  {dict(type_counts)}")
    llm_methods = len(METHODS) - 1
    show("LLM call budget", f"{len(questions)} x {llm_methods} = {len(questions) * llm_methods}")

    step(2, "Run all four methods on every question")
    runner = Transformer(llm, index)
    outcomes: dict[str, dict[str, Outcome]] = {m: {} for m in METHODS}
    started = time.perf_counter()
    for i, qa in enumerate(questions, start=1):
        for method in METHODS:
            outcomes[method][qa.id] = runner.run(method, qa.question)
        print(f"  [{i:>2}/{len(questions)}] {qa.id} done", flush=True)
    show("wall time", f"{time.perf_counter() - started:.1f} s")

    ranks = {
        m: {qa.id: first_relevant_rank(outcomes[m][qa.id].ranking, qa, doc_of) for qa in questions}
        for m in METHODS
    }

    step(3, "Retrieval quality and cost per method")
    # hit = a retrieved passage comes from one of the question's source documents.
    base_ms = statistics.mean(runner.stats["original"].total_ms or [0.0])
    rows = []
    for m in METHODS:
        r1, r5, mrr = metrics(list(ranks[m].values()))
        stats = runner.stats[m]
        extra = statistics.mean(stats.total_ms or [0.0]) - base_ms
        rows.append(
            [
                m,
                f"{r1:.0%}",
                f"{r5:.0%}",
                f"{mrr:.3f}",
                f"{stats.llm_calls / max(len(questions), 1):.0f}",
                "-" if m == "original" else f"+{max(extra, 0.0):.0f}",
            ]
        )
    table(
        ["method", "recall@1", "recall@5", f"MRR@{EVAL_CUTOFF}", "LLM calls/q", "extra ms/q"], rows
    )
    total_calls = sum(s.llm_calls for s in runner.stats.values())
    show("LLM calls in total", total_calls)
    show("LLM time in total", f"{sum(s.llm_ms for s in runner.stats.values()) / 1000:.1f} s")
    print("  Extra latency is mostly the LLM call; multi-query also runs 4 searches, not 1.")

    step(4, "Per question type (MRR)")
    rows = []
    for qtype in type_counts:
        subset = [qa for qa in questions if qa.type == qtype]
        cells = [f"{metrics([ranks[m][qa.id] for qa in subset])[2]:.2f}" for m in METHODS]
        rows.append([qtype, len(subset), *cells])
    table(["type", "n", *METHODS], rows)

    step(5, "Two examples: what the LLM actually searched with")

    # Pick the questions whose rank changed the most, in either direction, for any method.
    def change(qa: QA) -> float:
        base = 1.0 / (ranks["original"][qa.id] or EVAL_CUTOFF + 1)
        return max(abs(1.0 / (ranks[m][qa.id] or EVAL_CUTOFF + 1) - base) for m in METHODS)

    for qa in sorted(questions, key=lambda q: (-change(q), q.id))[:2]:
        print(f"\n  {qa.id} ({qa.type}): {qa.question}")
        print(f"    rewrite:   {short(outcomes['rewrite'][qa.id].queries[0])}")
        phrasings = outcomes["multi-query (RRF)"][qa.id].queries[1:]
        print("    phrasings:" + ("" if phrasings else " (none parsed from the reply)"))
        for phrasing in phrasings:
            print(f"      - {short(phrasing, 62)}")
        print(f"    HyDE:      {short(outcomes['HyDE'][qa.id].queries[0], 200)}")
        print(
            "    first right passage: "
            + ", ".join(f"{m} {fmt_rank(ranks[m][qa.id])}" for m in METHODS)
        )
    print("\n  The HyDE passage may state wrong facts; that is fine for search, never for answers.")


if __name__ == "__main__":
    run_main(main)
