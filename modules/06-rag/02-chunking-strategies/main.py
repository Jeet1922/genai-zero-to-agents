"""06.02: Chunking strategies, compared on the same documents and the same golden questions.

Implements five ways to cut documents into retrievable chunks: fixed-size word windows,
fixed-size windows with overlap, sentence packing, heading-aware packing with a breadcrumb
prefix ("Warranty Policy > Coverage periods: ..."), and recursive splitting on paragraph, line,
sentence, and word boundaries. Each strategy runs at several chunk sizes. For every
configuration it reports the number and length of chunks, document-level retrieval quality
(recall@1, recall@5, MRR), and a stricter "evidence hit": did a top-5 chunk contain the
golden answer's supporting quote? No chat model is used in this lesson.

Run it with:
    uv run python modules/06-rag/02-chunking-strategies/main.py
"""

import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from common import exit_missing, run_main
from common.docs import QA, load_documents, load_golden_qa
from common.llm import EmbeddingProvider, get_embedder
from common.retrieval import recall_at_k, reciprocal_rank
from common.utils import banner, show, step, table

try:
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "nlp")

SIZES = (60, 120, 250)  # chunk sizes in words
OVERLAP_FRACTION = 0.2  # fixed+overlap repeats 20% of each window in the next one
TOP_K = 5
EVIDENCE_WORDS = 8  # an evidence hit needs the first 8 words of the golden quote in one chunk
SHOWCASE_DOC = "warranty-policy.md"
SHOWCASE_QUESTION = "q27"  # a table question: chunk boundaries inside tables hurt the most

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
# A sentence ends at . ! or ? (optionally followed by a closing quote or bracket), then
# whitespace, then something that can start a sentence: an uppercase letter, digit, or quote.
# "$0.70" (no whitespace) and "e.g. the" (lowercase next) are therefore not split.
SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])")
RECURSIVE_SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True)
class Chunk:
    doc: str
    text: str


# --- Building blocks -----------------------------------------------------------------------
def word_count(text: str) -> int:
    return len(text.split())


def word_windows(text: str, size: int, overlap: int = 0) -> list[str]:
    """Consecutive windows of `size` words; each starts `size - overlap` words after the last."""
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def split_sentences(text: str) -> list[str]:
    """Regex sentence splitter. Every line is split separately, because in Markdown a line
    break usually means a new list item, table row, or heading."""
    sentences = []
    for line in text.splitlines():
        sentences += [s.strip() for s in SENTENCE_END.split(line) if s.strip()]
    return sentences


def pack(units: Sequence[str], max_words: int, joiner: str = " ") -> list[str]:
    """Greedily join units (sentences, paragraphs) into chunks of at most max_words words.

    A unit is never cut unless it alone is longer than max_words; then it is split into word
    windows. Packing keeps sentences whole, which is the whole point of the smarter strategies.
    """
    chunks: list[str] = []
    buffer: list[str] = []
    used = 0
    for unit in (u.strip() for u in units):
        n = word_count(unit)
        if n == 0:
            continue
        if used + n > max_words and buffer:
            chunks.append(joiner.join(buffer))
            buffer, used = [], 0
        if n > max_words:
            chunks += word_windows(unit, max_words)
            continue
        buffer.append(unit)
        used += n
    if buffer:
        chunks.append(joiner.join(buffer))
    return chunks


def doc_title(name: str, text: str) -> str:
    """The first level-1 heading, or the file name. html_to_text turns <h1> into '# '."""
    for line in text.splitlines():
        if (match := HEADING.match(line.strip())) and len(match.group(1)) == 1:
            return match.group(2)
    return name


# --- The five strategies -------------------------------------------------------------------
def fixed_size(title: str, text: str, size: int) -> list[str]:
    """Naive baseline: cut every `size` words, wherever that lands (mid-sentence, mid-table)."""
    return word_windows(text, size)


def fixed_overlap(title: str, text: str, size: int) -> list[str]:
    """Same windows, but neighbours share 20% of their words, so a fact that straddles a
    boundary appears whole in at least one chunk. Costs ~25% more chunks to embed and store."""
    return word_windows(text, size, overlap=int(size * OVERLAP_FRACTION))


def sentence_packed(title: str, text: str, size: int) -> list[str]:
    """Split into sentences, then pack whole sentences up to `size` words."""
    return pack(split_sentences(text), size)


def heading_sections(text: str) -> list[tuple[list[str], list[str]]]:
    """(heading path below the title, paragraphs) for each section of a Markdown text.

    The level-1 heading is the document title, so it is not part of the path. A stack of
    (level, heading) pairs handles nesting: a new '## B' pops '## A' and any '### A1' below it.
    """
    sections: list[tuple[list[str], list[str]]] = [([], [])]
    stack: list[tuple[int, str]] = []
    lines: list[str] = []

    def end_paragraph() -> None:
        if lines:
            sections[-1][1].append(" ".join(lines))
            lines.clear()

    for raw in text.splitlines():
        line = raw.strip()
        match = HEADING.match(line)
        if match:
            end_paragraph()
            level = len(match.group(1))
            if level == 1:
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2)))
            sections.append(([h for _, h in stack], []))
        elif line:
            lines.append(line)
        else:
            end_paragraph()
    end_paragraph()
    return [(path, paragraphs) for path, paragraphs in sections if paragraphs]


def heading_aware(title: str, text: str, size: int) -> list[str]:
    """Never mix two sections in one chunk; pack whole paragraphs within a section; prefix
    every chunk with a breadcrumb so the chunk says what it is about even out of context.

    "Ridgeline 2P Tent | HP-TENT-2P | Lifetime" means little alone. Prefixed with
    "Warranty Policy > Coverage periods by product: " it matches a warranty question.
    """
    chunks = []
    for path, paragraphs in heading_sections(text):
        breadcrumb = " > ".join([title, *path])
        chunks += [f"{breadcrumb}: {body}" for body in pack(paragraphs, size)]
    return chunks


def recursive_split(
    text: str, max_words: int, separators: Sequence[str] = RECURSIVE_SEPARATORS
) -> list[str]:
    """Split on the coarsest separator first; only pieces still too long are split again with
    the next, finer separator. Then neighbouring small pieces are merged back up to max_words.
    This is the idea behind the popular "recursive character text splitter", measured in words.
    """
    text = text.strip()
    if not text:
        return []
    if word_count(text) <= max_words:
        return [text]
    if not separators:
        return word_windows(text, max_words)
    separator, finer = separators[0], separators[1:]
    if separator not in text:
        return recursive_split(text, max_words, finer)
    pieces = text.split(separator)
    if separator == ". ":  # keep the period with its sentence
        pieces = [p + "." for p in pieces[:-1]] + pieces[-1:]
    parts: list[str] = []
    for piece in pieces:
        parts += recursive_split(piece, max_words, finer)
    # Merge with the separator that was removed, so paragraphs stay paragraphs.
    joiner = separator if separator in ("\n\n", "\n") else " "
    return pack(parts, max_words, joiner=joiner)


def recursive(title: str, text: str, size: int) -> list[str]:
    return recursive_split(text, size)


Strategy = Callable[[str, str, int], list[str]]
STRATEGIES: dict[str, Strategy] = {
    "fixed": fixed_size,
    "fixed+overlap": fixed_overlap,
    "sentences": sentence_packed,
    "headings": heading_aware,
    "recursive": recursive,
}
# Recursive splitting runs at one size only, to keep the lesson under two minutes on a CPU.
CONFIGS = [(name, size) for name in list(STRATEGIES)[:4] for size in SIZES] + [("recursive", 120)]


def chunk_corpus(docs: dict[str, str], strategy: str, size: int) -> list[Chunk]:
    chunker = STRATEGIES[strategy]
    return [
        Chunk(name, text)
        for name, body in docs.items()
        for text in chunker(doc_title(name, body), body, size)
    ]


# --- Embedding with an in-memory cache -----------------------------------------------------
class VectorCache:
    """Embed each configuration's chunks once and keep the matrix in memory for this run.

    Embedding is the slow part of the lesson. Nothing is written to disk: a cached matrix is
    only valid for the exact chunker, size, and embedding model that produced it.
    """

    def __init__(self, embedder: EmbeddingProvider) -> None:
        self.embedder = embedder
        self._matrices: dict[str, np.ndarray] = {}

    def get(self, key: str, texts: Sequence[str]) -> np.ndarray:
        if key not in self._matrices:
            vectors = np.asarray(self.embedder.embed(list(texts)), dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            self._matrices[key] = vectors / np.where(norms == 0, 1, norms)
        return self._matrices[key]


# --- Evaluation ------------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Lowercase, drop Markdown table pipes and bold markers, collapse whitespace."""
    text = text.replace("|", " ").replace("**", "").lower()
    return re.sub(r"\s+", " ", text).strip()


def evidence_key(qa: QA) -> str:
    return " ".join(normalize(qa.source_quote).split()[:EVIDENCE_WORDS])


@dataclass(frozen=True)
class Result:
    strategy: str
    size: int
    chunks: int
    mean_words: float
    max_words: int
    recall_1: float
    recall_5: float
    mrr: float
    evidence_5: float
    seconds: float


def evaluate(
    strategy: str,
    size: int,
    chunks: Sequence[Chunk],
    matrix: np.ndarray,
    queries: np.ndarray,
    golden: Sequence[QA],
    seconds: float,
) -> Result:
    """Document-level metrics (is the chunk from a source document?) and the evidence hit.

    Document-level recall is forgiving: any chunk of returns-policy.md counts, even one about
    a different rule. The evidence hit asks whether the passage that actually answers the
    question survived chunking intact and was retrieved. That is what the model will need.
    """
    order = np.argsort(-(queries @ matrix.T), axis=1)
    normalized = [normalize(c.text) for c in chunks]
    r1, r5, rr, evidence = [], [], [], []
    for qa, ranking in zip(golden, order, strict=True):
        ranked_docs = [chunks[int(j)].doc for j in ranking]
        relevant = set(qa.source_docs)
        r1.append(recall_at_k(ranked_docs, relevant, 1))
        r5.append(recall_at_k(ranked_docs, relevant, TOP_K))
        rr.append(reciprocal_rank(ranked_docs, relevant))
        key = evidence_key(qa)
        evidence.append(float(any(key in normalized[int(j)] for j in ranking[:TOP_K])))
    lengths = [word_count(c.text) for c in chunks]
    return Result(
        strategy,
        size,
        len(chunks),
        statistics.mean(lengths),
        max(lengths),
        statistics.mean(r1),
        statistics.mean(r5),
        statistics.mean(rr),
        statistics.mean(evidence),
        seconds,
    )


def best_of(results: Sequence[Result]) -> Result:
    """Most evidence hits; ties go to the higher MRR, then to fewer chunks (cheaper)."""
    return max(results, key=lambda r: (r.evidence_5, r.mrr, -r.chunks))


def main(embedder: EmbeddingProvider | None = None) -> None:
    banner("06.02 Chunking strategies")

    step(1, "Load documents and the answerable golden questions")
    docs = load_documents()
    golden = [qa for qa in load_golden_qa() if qa.type != "unanswerable"]
    show("documents", len(docs))
    show("total words", f"{sum(word_count(t) for t in docs.values()):,}")
    show("answerable questions", len(golden))
    show("example evidence key", f"{golden[0].id}: '{evidence_key(golden[0])}'")

    step(2, f"Same document, five chunkers: first chunk of {SHOWCASE_DOC} at 60 words")
    text = docs[SHOWCASE_DOC]
    title = doc_title(SHOWCASE_DOC, text)
    for name, chunker in STRATEGIES.items():
        pieces = chunker(title, text, 60)
        first = " ".join(pieces[0].split())
        print(f"\n  {name} ({len(pieces)} chunks, first chunk {word_count(first)} words)")
        print(f"    starts: {first[:70]}...")
        print(f"    ends:   ...{first[-70:]}")
    # The fixed chunks end wherever word 60 falls, often mid-sentence; the packed ones end on
    # a sentence or paragraph; the heading-aware one starts with a breadcrumb.
    print("\n  Where each chunk ends, and how it starts, is the whole difference.")

    step(3, f"Embed and evaluate {len(CONFIGS)} configurations")
    embedder = embedder or get_embedder("sentence-transformers")
    cache = VectorCache(embedder)
    queries = cache.get("golden questions", [qa.question for qa in golden])
    results: list[Result] = []
    chunks_by_config: dict[str, list[Chunk]] = {}
    for strategy, size in CONFIGS:
        start = time.perf_counter()
        chunks = chunk_corpus(docs, strategy, size)
        key = f"{strategy}/{size}"
        matrix = cache.get(key, [c.text for c in chunks])
        chunks_by_config[key] = chunks
        seconds = time.perf_counter() - start
        results.append(evaluate(strategy, size, chunks, matrix, queries, golden, seconds))
        show(key, f"{len(chunks)} chunks embedded in {seconds:.1f} s")

    step(4, "Results (answerable questions; evidence@5 = golden quote inside a top-5 chunk)")
    table(
        [
            "strategy",
            "size",
            "chunks",
            "mean words",
            "max",
            "recall@1",
            "recall@5",
            "MRR",
            "evidence@5",
        ],
        [
            [
                r.strategy,
                r.size,
                r.chunks,
                f"{r.mean_words:.0f}",
                r.max_words,
                f"{r.recall_1:.2f}",
                f"{r.recall_5:.2f}",
                f"{r.mrr:.2f}",
                f"{r.evidence_5:.2f}",
            ]
            for r in results
        ],
    )
    best = best_of(results)
    show("best configuration", f"{best.strategy} at {best.size} words")
    show("its evidence@5 / MRR", f"{best.evidence_5:.2f} / {best.mrr:.2f}")
    print(
        "  Notes: the embedding model reads at most ~256 tokens (~190 words), so the end of a"
        "\n  250-word chunk is invisible to it. Smaller chunks rank documents well but often"
        "\n  cut the evidence in half. Results depend on this corpus and this embedder: measure"
        "\n  on your own documents before choosing."
    )

    step(5, f"One table question, fixed/60 vs {best.strategy}/{best.size} (cached vectors)")
    qa = next(q for q in golden if q.id == SHOWCASE_QUESTION)
    q_vector = queries[golden.index(qa)]
    show("question", qa.question)
    show("evidence key", evidence_key(qa))
    for strategy, size in [("fixed", 60), (best.strategy, best.size)]:
        key = f"{strategy}/{size}"
        chunks = chunks_by_config[key]
        matrix = cache.get(key, [])  # already embedded: served from the in-memory cache
        top = int(np.argmax(matrix @ q_vector))
        has_evidence = evidence_key(qa) in normalize(chunks[top].text)
        print(f"\n  {key}: top-1 chunk from {chunks[top].doc}, evidence inside: {has_evidence}")
        print(f"    {chunks[top].text[:220].replace(chr(10), ' / ')}...")


if __name__ == "__main__":
    run_main(main)
