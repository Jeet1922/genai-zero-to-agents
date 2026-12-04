"""06.01: Retrieval-augmented generation (RAG) from scratch, with no framework.

Builds the whole pipeline in one file so every step is visible: load the company documents,
cut them into overlapping word chunks (remembering each chunk's document and section), embed the
chunks into an in-memory NumPy matrix, retrieve the top 4 chunks for a question, put them into a
prompt as numbered sources, and ask the chat model to answer only from those sources with
citations like [2]. Runs five golden questions of different types (one has no answer in the
documents) and contrasts two of them with the "closed-book" answer the model gives without
retrieval.

Run it with:
    uv run python modules/06-rag/01-rag-from-scratch/main.py
"""

import re
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from common import exit_missing, run_main
from common.docs import QA, Passage, load_documents, load_golden_qa
from common.llm import (
    EmbeddingProvider,
    LLMProvider,
    Message,
    Usage,
    get_embedder,
    get_provider,
)
from common.utils import banner, show, step, table

try:
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "nlp")

CHUNK_WORDS = 120  # long enough to hold a full policy rule, short enough to stay on one topic
OVERLAP_WORDS = 20  # repeated words at each boundary, so a sentence cut in half survives whole
TOP_K = 4
MAX_ANSWER_TOKENS = 250
I_DONT_KNOW = "I don't know based on the documents."

# One question of each type: lookup, table, multi-document, conflicting documents, unanswerable.
DEMO_QUESTION_IDS = ["q01", "q27", "q28", "q34", "q37"]
CLOSED_BOOK_COUNT = 2  # how many of them to also ask without retrieval

SYSTEM_PROMPT = (
    "You are a support assistant for Harbor & Pine Outfitters, an outdoor gear retailer. "
    "Answer only from the numbered sources in the user's message, not from your own knowledge. "
    "Cite the source of every fact with its number in square brackets, like [2]. "
    f"If the sources don't contain the answer, say '{I_DONT_KNOW}'"
)
CLOSED_BOOK_PROMPT = (
    "You are a support assistant for Harbor & Pine Outfitters, an outdoor gear retailer. "
    "Answer the customer's question in 1 to 3 sentences."
)

HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
# [2], [1][3] (two matches), [2, 4], [ 3 ]
CITATION = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")


# --- 1. Chunk ------------------------------------------------------------------------------
def word_windows(n_words: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """(start, end) word positions of fixed-size windows that overlap by `overlap` words.

    Each window starts `size - overlap` words after the previous one. The last window ends
    exactly at the last word, so no tiny leftover window repeats words already covered.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    spans = []
    for start in range(0, n_words, size - overlap):
        end = min(start + size, n_words)
        spans.append((start, end))
        if end == n_words:
            break
    return spans


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Split text into chunks of `size` words; neighbours share `overlap` words."""
    words = text.split()
    return [" ".join(words[a:b]) for a, b in word_windows(len(words), size, overlap)]


def chunk_document(
    name: str, text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS
) -> list[Passage]:
    """Chunk one document and label every chunk with its document and section.

    A fixed-size chunker knows nothing about structure, so a running "heading tracker" records
    which heading each word sits under. A chunk's section is the heading that covers most of
    its words. Keeping this metadata costs nothing now and lets the answer cite
    "warranty-policy.md > Coverage periods" instead of an anonymous blob of text.
    """
    words: list[str] = []
    sections: list[str] = []
    section = ""
    for line in text.splitlines():
        if match := HEADING.match(line.strip()):
            section = match.group(1)
        for word in line.split():
            if set(word) == {"#"}:  # the Markdown heading marker itself carries no meaning
                continue
            words.append(word)
            sections.append(section)
    chunks = []
    for i, (start, end) in enumerate(word_windows(len(words), size, overlap)):
        label = Counter(sections[start:end]).most_common(1)[0][0]
        chunks.append(Passage(name, label, " ".join(words[start:end]), f"{name}#{i}"))
    return chunks


# --- 2. Embed and store ------------------------------------------------------------------------
class InMemoryVectorStore:
    """The smallest possible vector store: one NumPy matrix plus the chunks it describes.

    Row i of `matrix` is the unit-length embedding of `chunks[i]`, so cosine similarity with a
    query is one matrix-vector product (05.02). A vector database adds persistence, filtering,
    and approximate search on top of exactly this idea.
    """

    def __init__(self, embedder: EmbeddingProvider, chunks: Sequence[Passage]) -> None:
        self.embedder = embedder
        self.chunks = list(chunks)
        self.matrix = self._normalize(embedder.embed([c.text for c in self.chunks]))

    @staticmethod
    def _normalize(vectors: Sequence[Sequence[float]]) -> np.ndarray:
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1, norms)

    def search(self, query: str, k: int = TOP_K) -> list[tuple[Passage, float]]:
        """Top-k chunks for the query, best first, with their cosine scores."""
        q = self._normalize(self.embedder.embed([query]))[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in top]


# --- 3. Augment: put the retrieved chunks into the prompt ---------------------------------------
def build_prompt(question: str, passages: Sequence[Passage]) -> list[Message]:
    """System message with the rules, user message with numbered sources and the question.

    Numbering the sources gives the model a short, unambiguous way to cite ([2]) and gives the
    application a way to map each citation back to a document. The explicit "I don't know"
    sentence matters: without it, a model that finds nothing relevant tends to answer anyway.
    """
    blocks = [
        f"[{i}] {p.doc} > {p.section}\n{p.text}" if p.section else f"[{i}] {p.doc}\n{p.text}"
        for i, p in enumerate(passages, start=1)
    ]
    user = (
        "Sources:\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQuestion: {question}\n"
        + "Answer in 1 to 3 sentences, citing sources like [1]."
    )
    return [Message.system(SYSTEM_PROMPT), Message.user(user)]


def extract_citations(answer: str, n_sources: int) -> list[int]:
    """Sorted, unique source numbers cited in the answer; numbers outside 1..n are ignored."""
    cited = {
        int(number)
        for group in CITATION.findall(answer)
        for number in group.split(",")
        if 1 <= int(number) <= n_sources
    }
    return sorted(cited)


# --- 4. Generate ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class RagAnswer:
    question: str
    answer: str
    hits: list[tuple[Passage, float]]
    cited: list[int]
    retrieval_ms: float
    generation_ms: float
    usage: Usage | None


def answer_question(llm: LLMProvider, store: InMemoryVectorStore, question: str) -> RagAnswer:
    """Retrieve -> augment -> generate, timing retrieval and generation separately."""
    start = time.perf_counter()
    hits = store.search(question, TOP_K)
    retrieval_ms = (time.perf_counter() - start) * 1000

    messages = build_prompt(question, [passage for passage, _ in hits])
    start = time.perf_counter()
    # Temperature 0: the same sources should give the same answer, which makes RAG testable.
    reply = llm.chat(messages, temperature=0, max_tokens=MAX_ANSWER_TOKENS)
    generation_ms = (time.perf_counter() - start) * 1000

    answer = reply.content.strip()
    return RagAnswer(
        question,
        answer,
        hits,
        extract_citations(answer, len(hits)),
        retrieval_ms,
        generation_ms,
        reply.usage,
    )


def closed_book(llm: LLMProvider, question: str) -> str:
    """The same model with no sources: whatever it 'remembers' or makes up."""
    messages = [Message.system(CLOSED_BOOK_PROMPT), Message.user(question)]
    return llm.chat(messages, temperature=0, max_tokens=MAX_ANSWER_TOKENS).content.strip()


# --- Output helpers ------------------------------------------------------------------------------
def says_i_dont_know(answer: str) -> bool:
    return "i don't know" in answer.replace("\u2019", "'").lower()


def right_doc_retrieved(qa: QA, result: RagAnswer, short: bool = False) -> str:
    """Did any retrieved chunk come from one of the question's source documents?"""
    if not qa.source_docs:
        return "n/a" if short else "n/a (no document answers this)"
    found = sorted({p.doc for p, _ in result.hits} & set(qa.source_docs))
    if not found:
        return "NO"
    return "yes" if short else f"yes ({', '.join(found)})"


def usage_text(usage: Usage | None) -> str:
    if usage is None:
        return "not reported by this provider"
    return f"{usage.input_tokens} in / {usage.output_tokens} out"


def print_prompt_preview(messages: Sequence[Message], width: int = 100) -> None:
    for message in messages:
        print(f"  --- {message.role} ---")
        for line in message.content.splitlines():
            print(f"  {line[:width]}{'...' if len(line) > width else ''}")


def print_answer(result: RagAnswer, indent: str = "") -> None:
    print(f"  {indent}answer:")
    for line in result.answer.splitlines() or [""]:
        print(f"  {indent}  {line}")
    if result.cited:
        for number in result.cited:
            passage = result.hits[number - 1][0]
            show(f"{indent}cited [{number}]", f"{passage.doc} > {passage.section}")
    else:
        show(f"{indent}cited sources", "none")


def main(
    provider: LLMProvider | None = None,
    embedder: EmbeddingProvider | None = None,
    questions: Sequence[QA] | None = None,
) -> None:
    banner("06.01 RAG from scratch")

    step(1, "Load the company documents")
    docs = load_documents()
    show("documents", len(docs))
    show("total words", f"{sum(len(t.split()) for t in docs.values()):,}")

    step(2, f"Chunk: {CHUNK_WORDS}-word windows, {OVERLAP_WORDS}-word overlap")
    chunks = [c for name, text in docs.items() for c in chunk_document(name, text)]
    lengths = [len(c.text.split()) for c in chunks]
    show("chunks", len(chunks))
    show("words per chunk (mean / min)", f"{statistics.mean(lengths):.0f} / {min(lengths)}")
    sample = chunks[1]
    show("sample chunk id", sample.id)
    show("sample chunk section", sample.section)
    show("sample chunk text", sample.text[:90] + "...")

    step(3, "Embed the chunks into an in-memory store")
    embedder = embedder or get_embedder("sentence-transformers")
    start = time.perf_counter()
    store = InMemoryVectorStore(embedder, chunks)
    show("embedder", getattr(embedder, "model", embedder.name))
    show("matrix shape (chunks, dims)", store.matrix.shape)
    show("embedding time", f"{(time.perf_counter() - start) * 1000:.0f} ms")

    llm = provider or get_provider()
    golden = {qa.id: qa for qa in load_golden_qa()}
    chosen = list(questions) if questions is not None else [golden[i] for i in DEMO_QUESTION_IDS]

    step(4, "One question end to end: retrieve, augment, generate")
    first = chosen[0]
    result = answer_question(llm, store, first.question)
    show("question", first.question)
    table(
        ["source", "doc", "section", "score"],
        [
            [f"[{i}]", p.doc, p.section[:30], f"{score:.3f}"]
            for i, (p, score) in enumerate(result.hits, start=1)
        ],
    )
    print("\n  The prompt sent to the model (long lines shortened):")
    print_prompt_preview(build_prompt(first.question, [p for p, _ in result.hits]))
    print()
    show("provider / model", f"{llm.name} / {llm.model}")
    print_answer(result)
    show("retrieval time", f"{result.retrieval_ms:.1f} ms")
    show("generation time", f"{result.generation_ms:.0f} ms")
    show("tokens", usage_text(result.usage))

    step(5, f"{len(chosen)} golden questions of different types")
    results = {first.id: result}
    for qa in chosen:
        result = results.get(qa.id) or answer_question(llm, store, qa.question)
        results[qa.id] = result
        print(f"\n  [{qa.id}, {qa.type}] {qa.question}")
        show("  expected", qa.answer)
        print_answer(result, indent="  ")
        show("  right doc retrieved", right_doc_retrieved(qa, result))
        show(
            "  time retrieve / generate",
            f"{result.retrieval_ms:.1f} ms / {result.generation_ms:.0f} ms",
        )
        show("  tokens", usage_text(result.usage))
    print()
    table(
        ["id", "type", "right doc retrieved", "citations", "said 'I don't know'"],
        [
            [
                qa.id,
                qa.type,
                right_doc_retrieved(qa, results[qa.id], short=True),
                results[qa.id].cited or "-",
                "yes" if says_i_dont_know(results[qa.id].answer) else "no",
            ]
            for qa in chosen
        ],
    )
    print(
        "  For the unanswerable question, 'I don't know' is the correct answer. For the others,"
        "\n  it means retrieval missed or the model was too cautious."
    )

    step(6, "Closed book vs RAG: the same model without retrieval")
    answerable = [qa for qa in chosen if qa.type != "unanswerable"][:CLOSED_BOOK_COUNT]
    for qa in answerable:
        print(f"\n  [{qa.id}] {qa.question}")
        show("  expected", qa.answer)
        show("  closed book (no sources)", closed_book(llm, qa.question))
        show("  RAG (with sources)", results[qa.id].answer)
    print(
        "\n  Without sources the model can only guess at Harbor & Pine's rules, and it guesses"
        "\n  fluently. With sources it can quote the actual policy and point to where it came from."
    )


if __name__ == "__main__":
    run_main(main)
