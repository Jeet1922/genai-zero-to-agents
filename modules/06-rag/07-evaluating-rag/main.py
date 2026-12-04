"""06.07: Evaluating RAG: retrieval metrics, LLM-as-judge, and the limits of the judge.

Runs one fixed RAG pipeline (dense top-4 retrieval, a grounded prompt with numbered sources,
temperature 0) on all 40 golden questions and scores it two ways:

- Retrieval: recall@1, recall@4, MRR (did a passage from the right document come back?) and
  evidence recall (did the exact sentence that holds the answer come back?).
- Generation: answer correctness and faithfulness graded by an LLM judge (validated with
  Pydantic), refusal accuracy on the unanswerable questions, and token-level F1 as a cheap,
  deterministic correctness proxy.

Then it turns the evaluation on itself: it counts position-bias flips when the judge compares
two answers in both orders, measures how often the judge agrees with token F1, and prints a
human spot-check sample for you to grade. Every result is saved to outputs/rag_eval.jsonl.

Run it with:
    uv run python modules/06-rag/07-evaluating-rag/main.py
"""

import json
import random
import re
import string
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from common import run_main
from common.config import REPO_ROOT
from common.docs import QA, load_documents, load_golden_qa, split_passages
from common.llm import (
    ChatResponse,
    EmbeddingProvider,
    LLMProvider,
    Message,
    StructuredOutputError,
    generate_structured,
    get_embedder,
    get_provider,
)
from common.retrieval import DenseIndex, Hit, recall_at_k, reciprocal_rank
from common.utils import banner, show, step, table

TOP_K = 4
REFUSAL = "I don't know based on the documents."
ANSWER_MAX_TOKENS = 160  # short answers keep the 40-question run fast on a laptop CPU
EVIDENCE_WORDS = 8  # how much of the golden quote must appear verbatim in the context
F1_PASS = 0.5  # token F1 at or above this counts as "correct" for the cheap proxy
JUDGE_RETRIES = 1  # one repair attempt per judge call, so the call budget stays bounded
POSITION_BIAS_QUESTIONS = 5
SPOT_CHECK_SIZE = 5
SPOT_CHECK_SEED = 7
OUTPUT_PATH = REPO_ROOT / "outputs" / "rag_eval.jsonl"

GROUNDED_SYSTEM = (
    "You are a support assistant for Harbor & Pine Outfitters, an outdoor gear retailer. "
    "Answer only from the numbered sources in the user's message, not from your own knowledge. "
    "Cite the source of every fact with its number in square brackets, like [2]. "
    "Answer in 1 to 3 sentences. "
    f"If the sources don't contain the answer, say '{REFUSAL}'"
)

CORRECTNESS_SYSTEM = (
    "You grade answers from a customer support assistant against a reference answer.\n"
    "- correct: states the key facts of the reference and nothing that contradicts it.\n"
    "- partially_correct: some key facts are right, but others are missing or wrong.\n"
    "- incorrect: wrong, contradicts the reference, or does not answer the question.\n"
    "Extra detail is fine if it does not contradict the reference. If the reference says the "
    "documents do not say, an answer that declines to answer is correct."
)

FAITHFULNESS_SYSTEM = (
    "You check whether an answer is supported by the context it was generated from. Split the "
    "answer into factual claims. A claim is supported only if the context states it or it "
    "follows directly from the context. Ignore citation markers like [1]. Do not use outside "
    "knowledge. faithful is true only if every claim is supported; list each unsupported claim."
)

PAIRWISE_SYSTEM = (
    "Two assistants answered the same customer question. Decide which answer is more correct "
    "and more helpful. Reply with the winner, A or B, and a one-sentence reason."
)


# ---------------------------------------------------------------------------------------------
# Judge schemas. The judge is just another LLM call, so its output is validated at the
# boundary exactly like any other structured output (04.04).
# ---------------------------------------------------------------------------------------------
class CorrectnessVerdict(BaseModel):
    verdict: Literal["correct", "partially_correct", "incorrect"]
    reason: str = Field(description="One sentence explaining the verdict")

    @field_validator("verdict", mode="before")
    @classmethod
    def _tidy(cls, value: Any) -> Any:
        # Small models write "Correct" or "partially correct"; accept those spellings.
        return value.strip().lower().replace(" ", "_") if isinstance(value, str) else value


class FaithfulnessVerdict(BaseModel):
    faithful: bool
    unsupported_claims: list[str] = Field(
        default_factory=list, description="Claims in the answer that the context does not support"
    )


class PairwiseVerdict(BaseModel):
    winner: Literal["A", "B"]
    reason: str = Field(description="One sentence")

    @field_validator("winner", mode="before")
    @classmethod
    def _tidy(cls, value: Any) -> Any:
        return value.strip().upper().removeprefix("ANSWER ") if isinstance(value, str) else value


class CountingProvider:
    """Wraps any provider and counts calls, without changing behavior (a decorator object)."""

    def __init__(self, inner: LLMProvider) -> None:
        self.inner, self.name, self.model, self.calls = inner, inner.name, inner.model, 0

    def chat(self, messages: Sequence[Message], **kwargs: Any) -> ChatResponse:
        self.calls += 1
        return self.inner.chat(messages, **kwargs)

    def __getattr__(self, attr: str) -> Any:  # stream, achat, astream pass straight through
        return getattr(self.inner, attr)


@dataclass
class EvalRecord:
    """Everything measured for one golden question. One line of outputs/rag_eval.jsonl."""

    id: str
    type: str
    question: str
    reference: str
    answer: str
    source_docs: list[str]
    retrieved_ids: list[str]
    retrieved_docs: list[str]
    latency_ms: float
    # Retrieval (None for unanswerable questions: there is no right passage to find).
    retrieval_hit: bool | None = None
    recall_at_1: float | None = None
    reciprocal_rank: float | None = None
    evidence_hit: bool | None = None
    # Generation.
    refused: bool = False
    f1: float = 0.0
    verdict: str | None = None
    verdict_reason: str = ""
    correct: bool = False
    faithful: bool | None = None
    unsupported_claims: list[str] = field(default_factory=list)
    failure: str | None = None


# ---------------------------------------------------------------------------------------------
# The pipeline under test. Deliberately plain: the point of this lesson is the measuring.
# ---------------------------------------------------------------------------------------------
def format_context(hits: Sequence[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] ({h.passage.doc} › {h.passage.section or 'intro'}) {h.passage.text}"
        for i, h in enumerate(hits, start=1)
    )


def grounded_messages(question: str, hits: Sequence[Hit]) -> list[Message]:
    return [
        Message.system(GROUNDED_SYSTEM),
        Message.user(f"Sources:\n{format_context(hits)}\n\nQuestion: {question}"),
    ]


def answer_question(llm: LLMProvider, index: DenseIndex, question: str) -> tuple[str, list[Hit]]:
    hits = index.search(question, k=TOP_K)
    reply = llm.chat(
        grounded_messages(question, hits), temperature=0.0, max_tokens=ANSWER_MAX_TOKENS
    )
    return reply.content.strip(), hits


# ---------------------------------------------------------------------------------------------
# Deterministic metrics: free, instant, and the same every run.
# ---------------------------------------------------------------------------------------------
ARTICLES = re.compile(r"\b(a|an|the)\b")
PUNCTUATION = set(string.punctuation)


def normalize_answer(text: str) -> str:
    """SQuAD normalization: lowercase, drop punctuation, drop a/an/the, collapse whitespace.

    It makes "The refund takes 5 days." and "refund takes 5 days" compare equal, so F1
    measures shared content words instead of formatting.
    """
    text = "".join(ch for ch in text.lower() if ch not in PUNCTUATION)
    return " ".join(ARTICLES.sub(" ", text).split())


def token_f1(prediction: str, reference: str) -> float:
    """Harmonic mean of token precision and recall (the SQuAD answer metric).

    precision = shared tokens / answer tokens      (penalizes padding and chatter)
    recall    = shared tokens / reference tokens   (penalizes missing facts)
    Shared tokens are counted with multiplicity: Counter & Counter keeps the minimum count.
    """
    pred, ref = normalize_answer(prediction).split(), normalize_answer(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    same = sum((Counter(pred) & Counter(ref)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def is_refusal(answer: str) -> bool:
    """Deterministic refusal check: the exact refusal phrase, ignoring case and punctuation."""
    return normalize_answer(REFUSAL) in normalize_answer(answer.replace("’", "'"))


def evidence_key(quote: str, words: int = EVIDENCE_WORDS) -> str:
    """First few words of the golden quote, lowercased, with markdown table pipes removed."""
    return " ".join(quote.replace("|", " ").split()[:words]).lower()


def evidence_found(quote: str, hits: Sequence[Hit]) -> bool:
    """Did the sentence that holds the answer reach the model? Stricter than a document hit:
    the right document can be retrieved while the passage with the answer is not."""
    context = " ".join(" ".join(h.passage.text for h in hits).replace("|", " ").split()).lower()
    return evidence_key(quote) in context


# ---------------------------------------------------------------------------------------------
# LLM judges. Each returns None when the judge never produced valid JSON: a judge failure is
# reported as its own category, never silently counted as a pass or a fail.
# ---------------------------------------------------------------------------------------------
def judge_correctness(
    judge: LLMProvider, question: str, reference: str, answer: str
) -> CorrectnessVerdict | None:
    messages = [
        Message.system(CORRECTNESS_SYSTEM),
        Message.user(f"Question: {question}\nReference answer: {reference}\nAnswer: {answer}"),
    ]
    try:
        return generate_structured(judge, messages, CorrectnessVerdict, max_retries=JUDGE_RETRIES)
    except StructuredOutputError:
        return None


def judge_faithfulness(
    judge: LLMProvider, answer: str, hits: Sequence[Hit]
) -> FaithfulnessVerdict | None:
    messages = [
        Message.system(FAITHFULNESS_SYSTEM),
        Message.user(f"Context:\n{format_context(hits)}\n\nAnswer: {answer}"),
    ]
    try:
        return generate_structured(judge, messages, FaithfulnessVerdict, max_retries=JUDGE_RETRIES)
    except StructuredOutputError:
        return None


def judge_pairwise(
    judge: LLMProvider, question: str, answer_a: str, answer_b: str
) -> Literal["A", "B"] | None:
    messages = [
        Message.system(PAIRWISE_SYSTEM),
        Message.user(f"Question: {question}\n\nAnswer A: {answer_a}\n\nAnswer B: {answer_b}"),
    ]
    try:
        return generate_structured(
            judge, messages, PairwiseVerdict, max_retries=JUDGE_RETRIES
        ).winner
    except StructuredOutputError:
        return None


# ---------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------
def select_questions(golden: Sequence[QA], limit: int | None) -> list[QA]:
    """All questions, or `limit` of them taken round-robin across types (so a small run still
    includes an unanswerable one), returned in golden-set order."""
    if limit is None or limit >= len(golden):
        return list(golden)
    by_type: dict[str, list[QA]] = defaultdict(list)
    for qa in golden:
        by_type[qa.type].append(qa)
    chosen: list[QA] = []
    while len(chosen) < limit:
        for qas in by_type.values():
            if qas and len(chosen) < limit:
                chosen.append(qas.pop(0))
    order = {qa.id: i for i, qa in enumerate(golden)}
    return sorted(chosen, key=lambda qa: order[qa.id])


def categorize(record: EvalRecord) -> str | None:
    """Name the first thing that went wrong, in pipeline order. None means "looks fine".

    The order matters: when retrieval missed, the generator never had a chance, so blaming the
    prompt would send you to fix the wrong stage.
    """
    if record.type == "unanswerable":
        return None if record.refused else "generation error (answered instead of refusing)"
    if record.verdict is None:
        return "judge error (no valid verdict)"
    if not record.retrieval_hit and not record.correct:
        return "retrieval miss"
    if record.correct != (record.f1 >= F1_PASS):
        return "judge disagreement (judge vs token F1)"
    if not record.correct and record.refused:
        return "generation error (refused despite evidence)"
    if not record.correct:
        return "generation error (wrong or incomplete)"
    if record.faithful is False:
        return "generation error (unsupported claims)"
    return None


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def short(text: str, width: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def metric_row(label: str, records: Sequence[EvalRecord]) -> list[object]:
    answerable = [r for r in records if r.type != "unanswerable"]
    unanswerable = [r for r in records if r.type == "unanswerable"]
    judged = [r for r in records if r.verdict is not None]
    faithful = [r for r in records if r.faithful is not None]
    return [
        label,
        len(records),
        pct(mean([float(bool(r.retrieval_hit)) for r in answerable])),
        pct(mean([float(bool(r.evidence_hit)) for r in answerable])),
        pct(mean([float(r.correct) for r in judged])),
        pct(mean([float(bool(r.faithful)) for r in faithful])),
        "-" if not answerable else f"{mean([r.f1 for r in answerable]):.2f}",
        pct(mean([float(r.refused) for r in unanswerable])),
    ]


def save_jsonl(records: Sequence[EvalRecord], path: Path, model: str, judge_model: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({**asdict(r), "model": model, "judge_model": judge_model}) + "\n")


def main(
    provider: LLMProvider | None = None,
    judge: LLMProvider | None = None,
    embedder: EmbeddingProvider | None = None,
    limit: int | None = None,
    output_path: Path = OUTPUT_PATH,
) -> None:
    banner("06.07 Evaluating RAG: retrieval metrics, LLM-as-judge, judge limits")
    started = time.perf_counter()

    step(1, "The pipeline under test")
    base = provider or get_provider()
    llm = CountingProvider(base)
    # By default the judge is the same model that wrote the answers. That is the cheapest
    # setup and also the weakest: a model tends to rate its own style highly (self-preference).
    # In production, judge with a different, stronger model, and validate it against humans.
    grader = CountingProvider(judge or base)
    embedder = embedder or get_embedder("sentence-transformers")
    passages = split_passages(load_documents())
    index = DenseIndex(embedder, passages)
    questions = select_questions(load_golden_qa(), limit)
    show("generator", f"{llm.name} / {llm.model}")
    show("judge", f"{grader.name} / {grader.model}")
    show("embedder", getattr(embedder, "model", embedder.name))
    show("passages indexed", len(passages))
    show("retrieval", f"dense cosine, top-{TOP_K}")
    show("questions", f"{len(questions)} ({dict(Counter(qa.type for qa in questions))})")
    n_pairs = min(POSITION_BIAS_QUESTIONS, sum(qa.type != "unanswerable" for qa in questions))
    show(
        "LLM call budget",
        f"~{len(questions)} answers + up to {2 * len(questions)} judge + {2 * n_pairs} pairwise",
    )

    step(2, "Run the pipeline on every question")
    records: list[EvalRecord] = []
    hits_by_id: dict[str, list[Hit]] = {}
    for qa in questions:
        t0 = time.perf_counter()
        answer, hits = answer_question(llm, index, qa.question)
        hits_by_id[qa.id] = hits
        docs = [h.passage.doc for h in hits]
        record = EvalRecord(
            id=qa.id,
            type=qa.type,
            question=qa.question,
            reference=qa.answer,
            answer=answer,
            source_docs=qa.source_docs,
            retrieved_ids=[h.passage.id for h in hits],
            retrieved_docs=docs,
            latency_ms=(time.perf_counter() - t0) * 1000,
            refused=is_refusal(answer),
            f1=token_f1(answer, qa.answer),
        )
        if qa.type != "unanswerable":
            relevant = set(qa.source_docs)
            record.retrieval_hit = bool(recall_at_k(docs, relevant, TOP_K))
            record.recall_at_1 = recall_at_k(docs, relevant, 1)
            record.reciprocal_rank = reciprocal_rank(docs, relevant)
            record.evidence_hit = evidence_found(qa.source_quote, hits)
        records.append(record)
        retrieval = {True: "hit ", False: "miss", None: "  - "}[record.retrieval_hit]
        print(
            f"  {qa.id} {qa.type:<12} {retrieval}  {record.latency_ms / 1000:4.1f}s"
            f"  {short(answer, 44)}"
        )

    answerable = [r for r in records if r.type != "unanswerable"]
    unanswerable = [r for r in records if r.type == "unanswerable"]

    step(3, f"Retrieval metrics ({len(answerable)} answerable questions)")
    # A document hit says "a passage from the right file came back". Evidence recall asks the
    # stricter question: "did the sentence with the answer come back?" A long policy file can
    # be a hit while the one paragraph that matters sat at rank 7.
    table(
        ["metric", "value", "meaning"],
        [
            [
                "recall@1",
                pct(mean([r.recall_at_1 or 0.0 for r in answerable])),
                "top passage is from a source doc",
            ],
            [
                "recall@4",
                pct(mean([float(bool(r.retrieval_hit)) for r in answerable])),
                "any of the 4 is from a source doc",
            ],
            [
                f"MRR@{TOP_K}",
                f"{mean([r.reciprocal_rank or 0.0 for r in answerable]) or 0:.3f}",
                "1/rank of first source-doc passage",
            ],
            [
                "evidence recall",
                pct(mean([float(bool(r.evidence_hit)) for r in answerable])),
                f"first {EVIDENCE_WORDS} words of the golden quote are in the context",
            ],
        ],
    )
    doc_not_evidence = [r.id for r in answerable if r.retrieval_hit and not r.evidence_hit]
    show("doc hit, but evidence missing", doc_not_evidence or "none")

    step(4, "Deterministic generation metrics (no LLM needed)")
    show(
        "refusal accuracy",
        f"{sum(r.refused for r in unanswerable)}/{len(unanswerable)} unanswerable questions refused",
    )
    show(
        "false refusals",
        f"{sum(r.refused for r in answerable)}/{len(answerable)} answerable questions refused",
    )
    show("mean token F1", f"{mean([r.f1 for r in answerable]) or 0:.2f} (vs reference answer)")
    show(f"token F1 >= {F1_PASS}", f"{sum(r.f1 >= F1_PASS for r in answerable)}/{len(answerable)}")
    print("  Token F1 rewards word overlap. A correct answer phrased differently, or padded with")
    print("  citations and extra detail, scores low: useful as a cheap trend line, not as a grade.")

    step(5, "LLM-as-judge: answer correctness and faithfulness")
    for record in records:
        verdict = judge_correctness(grader, record.question, record.reference, record.answer)
        if verdict is not None:
            record.verdict, record.verdict_reason = verdict.verdict, verdict.reason
            record.correct = verdict.verdict == "correct"
        # A refusal makes no factual claims, so there is nothing to check: skip the call.
        if not record.refused:
            faith = judge_faithfulness(grader, record.answer, hits_by_id[record.id])
            if faith is not None:
                record.faithful, record.unsupported_claims = (
                    faith.faithful,
                    faith.unsupported_claims,
                )
    verdicts = Counter(r.verdict or "no valid verdict" for r in records)
    show("correctness verdicts", dict(verdicts))
    show(
        "faithfulness judged", f"{sum(r.faithful is not None for r in records)} (refusals skipped)"
    )
    show("unfaithful answers", [r.id for r in records if r.faithful is False] or "none")
    example = next((r for r in records if r.unsupported_claims), None)
    if example:
        show(
            f"example ({example.id}) unsupported", short("; ".join(example.unsupported_claims), 60)
        )

    step(6, "Report: overall and per question type")
    headers = [
        "type",
        "n",
        "recall@4",
        "evidence",
        "judge correct",
        "faithful",
        "mean F1",
        "refusal acc",
    ]
    by_type: dict[str, list[EvalRecord]] = defaultdict(list)
    for r in records:
        by_type[r.type].append(r)
    table(
        headers, [*[metric_row(t, rs) for t, rs in by_type.items()], metric_row("OVERALL", records)]
    )

    step(7, "Failures and flags, by the first stage that went wrong")
    for r in records:
        r.failure = categorize(r)
    flagged = [r for r in records if r.failure]
    show("by category", dict(Counter(r.failure for r in flagged)) or "none")
    for r in flagged:
        detail = r.verdict_reason or "; ".join(r.unsupported_claims) or r.answer
        print(f"  {r.id} [{r.type}] {r.failure}")
        print(f"      Q: {short(r.question, 64)}")
        print(
            f"      judge={r.verdict}  F1={r.f1:.2f}  docs={r.retrieved_docs[:2]}  why: {short(detail, 50)}"
        )

    step(8, "Limits of the judge")
    # (1) Position bias: the same two answers, shown in both orders. A consistent judge picks
    # the same underlying answer both times. A "flip" means the order decided, not the content.
    pair_pool = [r for r in answerable if not r.refused][:POSITION_BIAS_QUESTIONS]
    flips = first_slot = valid = 0
    for r in pair_pool:
        first = judge_pairwise(grader, r.question, r.answer, r.reference)  # A = pipeline
        second = judge_pairwise(grader, r.question, r.reference, r.answer)  # A = reference
        if first is None or second is None:
            continue
        valid += 1
        first_slot += (first == "A") + (second == "A")
        picked_pipeline_first, picked_pipeline_second = first == "A", second == "B"
        flips += picked_pipeline_first != picked_pipeline_second
    print("  (1) Position bias: pipeline answer vs. reference answer, judged in both orders")
    show("pairs judged in both orders", f"{valid}/{len(pair_pool)}")
    show("flips (order changed winner)", f"{flips}/{valid}")
    show("answer in slot A won", f"{first_slot}/{2 * valid} times (50% = no slot preference)")
    print("      Mitigation: judge both orders and keep only consistent verdicts, or randomize.")

    # (2) Agreement with the cheap metric. High agreement means F1 can stand in for the judge
    # on quick runs; disagreements are exactly the items worth a human look.
    pairs = [(r.correct, r.f1 >= F1_PASS) for r in answerable if r.verdict is not None]
    agree = sum(j == f for j, f in pairs)
    print(f"\n  (2) Judge verdict == 'correct' vs. token F1 >= {F1_PASS}")
    table(
        ["", "F1 pass", "F1 fail"],
        [
            ["judge correct", sum(j and f for j, f in pairs), sum(j and not f for j, f in pairs)],
            [
                "judge not correct",
                sum(f and not j for j, f in pairs),
                sum(not j and not f for j, f in pairs),
            ],
        ],
    )
    show("agreement", f"{agree}/{len(pairs)} ({pct(agree / len(pairs) if pairs else None)})")
    print("      'judge correct, F1 fail' is usually a verbose but right answer; 'judge not")
    print("      correct, F1 pass' is usually the judge missing a wrong number among right words.")

    step(9, f"Human spot-check: grade these {min(SPOT_CHECK_SIZE, len(records))} yourself")
    # Random, not hand-picked, so the sample is honest. Compare your grades with the judge's:
    # that agreement rate is the number that tells you how far to trust step 5.
    for r in random.Random(SPOT_CHECK_SEED).sample(records, min(SPOT_CHECK_SIZE, len(records))):
        print(f"\n  {r.id} [{r.type}]")
        print(f"    question:  {r.question}")
        print(f"    reference: {r.reference}")
        print(f"    answer:    {short(r.answer, 200)}")
        print(f"    judge:     {r.verdict} ({short(r.verdict_reason, 80)})")
        print("    your grade: correct / partially_correct / incorrect ?")

    step(10, "Save results and report cost")
    save_jsonl(records, output_path, llm.model, grader.model)
    shown = (
        output_path.relative_to(REPO_ROOT) if output_path.is_relative_to(REPO_ROOT) else output_path
    )
    show("saved", f"{len(records)} records -> {shown}")
    show("generator calls", llm.calls)
    show("judge calls", grader.calls)
    show("total LLM calls", llm.calls + grader.calls)
    show("total time", f"{time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    run_main(main)
