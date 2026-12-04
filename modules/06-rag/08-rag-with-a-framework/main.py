"""06.08: The same RAG pipeline with a framework (LangChain), compared with a hand-built one.

Builds the 06.01 pipeline twice over the company documents: once by hand (character chunks,
DenseIndex, a grounded prompt, one chat call) and once with LangChain (Document,
RecursiveCharacterTextSplitter, an Embeddings adapter around our embedding model,
InMemoryVectorStore, ChatPromptTemplate, and an LCEL chain). Runs the same golden questions
through both and compares recall@4, refusal accuracy, token F1, latency, and lines of pipeline
code. Then it shows what the framework did for you, what it hid, and how to see the exact
prompt it sent.

Run it with:
    uv run python modules/06-rag/08-rag-with-a-framework/main.py
"""

import re
import string
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common import exit_missing, run_main
from common.config import get_settings
from common.docs import QA, Passage, load_documents, load_golden_qa
from common.llm import EmbeddingProvider, LLMProvider, Message, get_embedder, get_provider
from common.retrieval import DenseIndex, recall_at_k
from common.utils import banner, show, step, table

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.messages import BaseMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompt_values import PromptValue
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError as exc:
    exit_missing(exc, "rag")

# 06.01 cuts 120-word chunks (about 700 characters). Here both pipelines count characters with
# len(), so their chunk sizes match exactly.
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 4
REFUSAL = "I don't know based on the documents."
SYSTEM_PROMPT = (
    "You are a support assistant for Harbor & Pine Outfitters, an outdoor gear retailer. "
    "Answer only from the numbered sources in the user's message, not from your own knowledge. "
    "Cite the source of every fact with its number in square brackets, like [2]. "
    "Answer in 1 to 3 sentences. "
    f"If the sources don't contain the answer, say '{REFUSAL}'"
)
# One template string for both pipelines, so any difference in answers comes from chunking,
# retrieval, or the model call, never from different wording.
USER_TEMPLATE = "Sources:\n{context}\n\nQuestion: {question}"
SHOW_ANSWERS = 3


# --- hand-built pipeline ---
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    # Windows of up to `size` characters, cut at the last space so words stay whole; each new
    # window starts `overlap` characters before the previous one ended.
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut != -1 else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        # Start the next window at a word boundary inside the overlap region.
        start = text.find(" ", end - overlap, end) + 1 or end - overlap
    return [c for c in chunks if c]


class HandBuiltRAG:
    def __init__(self, llm: LLMProvider, embedder: EmbeddingProvider, docs: dict[str, str]):
        passages = [
            Passage(doc=name, section="", text=chunk, id=f"{name}#{i}")
            for name, text in docs.items()
            for i, chunk in enumerate(chunk_text(text))
        ]
        self.index = DenseIndex(embedder, passages)
        self.llm = llm

    def answer(self, question: str) -> tuple[str, list[str]]:
        passages = [hit.passage for hit in self.index.search(question, k=TOP_K)]
        context = "\n\n".join(f"[{i}] ({p.doc}) {p.text}" for i, p in enumerate(passages, 1))
        messages = [
            Message.system(SYSTEM_PROMPT),
            Message.user(USER_TEMPLATE.format(context=context, question=question)),
        ]
        reply = self.llm.chat(messages, temperature=0.0)
        return reply.content.strip(), [p.doc for p in passages]


# --- end ---


# --- langchain pipeline ---
class EmbeddingsAdapter(Embeddings):
    # LangChain's vector stores call embed_documents / embed_query; our models expose embed().
    # The adapter translates one interface to the other, so the same local model serves both
    # pipelines and nothing extra is downloaded.
    def __init__(self, inner: EmbeddingProvider) -> None:
        self.inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed([text])[0]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] ({d.metadata.get('source', 'unknown')}) {d.page_content.strip()}"
        for i, d in enumerate(docs, 1)
    )


def build_langchain_rag(
    docs: dict[str, str], embedder: EmbeddingProvider, llm: Runnable, tap: Runnable
) -> tuple[Runnable, Any, int]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(
        [Document(page_content=text, metadata={"source": name}) for name, text in docs.items()]
    )
    store = InMemoryVectorStore(embedding=EmbeddingsAdapter(embedder))
    store.add_documents(chunks)
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", USER_TEMPLATE)])
    # LCEL: `|` pipes one Runnable's output into the next. The dict runs both branches on the
    # same input (the question string): the retriever branch turns it into formatted sources,
    # RunnablePassthrough forwards it unchanged. The prompt fills {context} and {question}.
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | tap
        | llm
        | StrOutputParser()
    )
    return chain, retriever, len(chunks)


# --- end ---


# ---------------------------------------------------------------------------------------------
# Glue: plugging our provider into LangChain (used in tests and for non-Ollama providers).
# ---------------------------------------------------------------------------------------------
ROLE_OF = {"system": "system", "human": "user", "ai": "assistant"}


def to_common_messages(messages: Sequence[BaseMessage]) -> list[Message]:
    """LangChain messages carry a `type` ("system", "human", "ai"); ours carry a `role`."""
    converted = []
    for m in messages:
        # content is usually a string; multimodal messages use a list of parts.
        content = m.content if isinstance(m.content, str) else str(m.content)
        converted.append(Message(role=ROLE_OF.get(m.type, "user"), content=content))  # type: ignore[arg-type]
    return converted


def provider_as_runnable(provider: LLMProvider) -> Runnable:
    """Wrap any LLMProvider as a LangChain Runnable: prompt value in, answer string out.

    This is the adapter pattern in the other direction: instead of teaching our code
    LangChain's chat model interface, we hand LangChain a plain function it can pipe into.
    """

    def call(prompt_value: PromptValue) -> str:
        reply = provider.chat(to_common_messages(prompt_value.to_messages()), temperature=0.0)
        return reply.content

    return RunnableLambda(call)


def langchain_llm(provider: LLMProvider | None) -> tuple[Runnable, str]:
    """ChatOllama when the course is configured for Ollama; otherwise wrap our provider."""
    settings = get_settings()
    if provider is None and settings.provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            exit_missing(exc, "rag")
        chat = ChatOllama(model=settings.ollama_model, base_url=settings.ollama_host, temperature=0)
        return chat, f"ChatOllama ({settings.ollama_model})"
    inner = provider or get_provider()
    return provider_as_runnable(inner), f"our {inner.name} provider via RunnableLambda"


class PromptTap:
    """A pass-through step that prints the exact prompt the model receives, the first time only.

    Frameworks build the final prompt for you; a tap is how you look at it without changing
    the chain. Put it between the prompt template and the model.
    """

    def __init__(self) -> None:
        self.printed = False

    def show(self, prompt_value: PromptValue) -> PromptValue:
        if not self.printed:
            self.printed = True
            print("  ---- exact prompt sent to the model (from the tap) ----")
            for line in prompt_value.to_string().splitlines():
                print(f"  | {line}")
            print("  ---- end of prompt ----")
        return prompt_value


# ---------------------------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------------------------
ARTICLES = re.compile(r"\b(a|an|the)\b")
PUNCTUATION = set(string.punctuation)


def normalize_answer(text: str) -> str:
    text = "".join(ch for ch in text.lower() if ch not in PUNCTUATION)
    return " ".join(ARTICLES.sub(" ", text).split())


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD token F1 (06.07)."""
    pred, ref = normalize_answer(prediction).split(), normalize_answer(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    same = sum((Counter(pred) & Counter(ref)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def is_refusal(answer: str) -> bool:
    return normalize_answer(REFUSAL) in normalize_answer(answer.replace("’", "'"))


def count_pipeline_lines(start_marker: str, source: Path = Path(__file__)) -> int:
    """Non-blank, non-comment lines between `start_marker` and the next `# --- end ---`."""
    count, inside = 0, False
    for line in source.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == start_marker:
            inside = True
        elif inside and stripped == "# --- end ---":
            return count
        elif inside and stripped and not stripped.startswith("#"):
            count += 1
    return count


def select_questions(golden: Sequence[QA], limit: int) -> list[QA]:
    """`limit` questions round-robin across types (includes unanswerable ones), golden order."""
    by_type: dict[str, list[QA]] = defaultdict(list)
    for qa in golden:
        by_type[qa.type].append(qa)
    chosen: list[QA] = []
    while len(chosen) < min(limit, len(golden)):
        for qas in by_type.values():
            if qas and len(chosen) < limit:
                chosen.append(qas.pop(0))
    order = {qa.id: i for i, qa in enumerate(golden)}
    return sorted(chosen, key=lambda qa: order[qa.id])


@dataclass
class RunStats:
    answers: dict[str, str] = field(default_factory=dict)
    hits: list[float] = field(default_factory=list)
    refusals: list[bool] = field(default_factory=list)
    f1: list[float] = field(default_factory=list)
    latency_s: list[float] = field(default_factory=list)


def record(stats: RunStats, qa: QA, answer: str, docs: list[str], seconds: float) -> None:
    stats.answers[qa.id] = answer
    stats.latency_s.append(seconds)
    if qa.type == "unanswerable":
        stats.refusals.append(is_refusal(answer))
    else:
        stats.hits.append(recall_at_k(docs, set(qa.source_docs), TOP_K))
        stats.f1.append(token_f1(answer, qa.answer))


def avg(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def short(text: str, width: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def timed[T](fn: Callable[[], T]) -> tuple[T, float]:
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


def main(
    provider: LLMProvider | None = None,
    embedder: EmbeddingProvider | None = None,
    limit: int = 10,
) -> None:
    banner("06.08 RAG with a framework: LangChain vs. the hand-built pipeline")

    step(1, "Load the documents and the questions")
    docs = load_documents()
    questions = select_questions(load_golden_qa(), limit)
    embedder = embedder or get_embedder("sentence-transformers")
    llm = provider or get_provider()
    show("documents", len(docs))
    show("questions", f"{len(questions)} ({dict(Counter(qa.type for qa in questions))})")
    show("embedder", getattr(embedder, "model", embedder.name))

    step(2, f"Hand-built pipeline (chunks of {CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap)")
    hand, build_s = timed(lambda: HandBuiltRAG(llm, embedder, docs))
    show("chunks", len(hand.index.passages))
    show("index build", f"{build_s:.1f} s")
    show("model", f"{llm.name} / {llm.model}")

    step(3, "LangChain pipeline (same chunk size, overlap, k, and prompt text)")
    lc_llm, lc_llm_label = langchain_llm(provider)
    tap = PromptTap()
    (chain, retriever, n_chunks), lc_build_s = timed(
        lambda: build_langchain_rag(docs, embedder, lc_llm, RunnableLambda(tap.show))
    )
    show("chunks", n_chunks)
    show("index build", f"{lc_build_s:.1f} s")
    show("model", lc_llm_label)
    show("retriever", f"{type(retriever).__name__}, search_type={retriever.search_type!r}")
    show("retriever search_kwargs", retriever.search_kwargs)
    show("chain steps", " | ".join(type(s).__name__ for s in getattr(chain, "steps", [])))

    step(4, "Run the same questions through both pipelines")
    print("  The tap prints the first LangChain prompt in full; compare it with USER_TEMPLATE.")
    hand_stats, lc_stats = RunStats(), RunStats()
    for qa in questions:
        (answer, hand_docs), seconds = timed(lambda qa=qa: hand.answer(qa.question))
        record(hand_stats, qa, answer, hand_docs, seconds)
        # The chain returns only the answer string. To score retrieval we ask the retriever
        # again: same query, same index, same result (it is deterministic), outside the timer.
        lc_answer, lc_seconds = timed(lambda qa=qa: str(chain.invoke(qa.question)).strip())
        lc_docs = [d.metadata["source"] for d in retriever.invoke(qa.question)]
        record(lc_stats, qa, lc_answer, lc_docs, lc_seconds)
        print(f"  {qa.id} {qa.type:<12} hand {seconds:4.1f}s   langchain {lc_seconds:4.1f}s")

    step(5, "Compare")
    n_answerable = len(hand_stats.hits)
    n_unanswerable = len(hand_stats.refusals)
    hand_loc = count_pipeline_lines("# --- hand-built pipeline ---")
    lc_loc = count_pipeline_lines("# --- langchain pipeline ---")
    table(
        ["metric", "hand-built", "LangChain"],
        [
            [
                f"recall@{TOP_K} (doc hit, n={n_answerable})",
                f"{avg(hand_stats.hits):.0%}",
                f"{avg(lc_stats.hits):.0%}",
            ],
            [
                f"refusal accuracy (n={n_unanswerable})",
                f"{sum(hand_stats.refusals)}/{n_unanswerable}",
                f"{sum(lc_stats.refusals)}/{n_unanswerable}",
            ],
            ["token F1 vs reference", f"{avg(hand_stats.f1):.2f}", f"{avg(lc_stats.f1):.2f}"],
            [
                "mean latency per question",
                f"{avg(hand_stats.latency_s):.2f} s",
                f"{avg(lc_stats.latency_s):.2f} s",
            ],
            ["chunks", len(hand.index.passages), n_chunks],
            ["lines of pipeline code", hand_loc, lc_loc],
        ],
    )
    print("  Lines are counted in this file between the marker comments (no blanks, no comments).")
    print("  Retrieval differs only because the two splitters cut the text in different places.")

    print()
    for qa in [q for q in questions if q.type != "unanswerable"][:SHOW_ANSWERS]:
        print(f"  {qa.id}: {qa.question}")
        print(f"    hand-built: {short(hand_stats.answers[qa.id], 90)}")
        print(f"    LangChain:  {short(lc_stats.answers[qa.id], 90)}")

    step(6, "What the framework did for you, and what it hid")
    print("  Did for you:")
    print("    - Splitting: RecursiveCharacterTextSplitter tries paragraph, line, word, then")
    print("      character breaks, and keeps the source metadata on every chunk.")
    print("    - Storage and search: InMemoryVectorStore embedded, stored, and ranked by cosine.")
    print(
        "    - Prompt filling, message roles, parallel branches, and output parsing in one chain."
    )
    print(
        "    - A uniform interface: swap the store, the model, or the retriever without rewiring."
    )
    print("  Hid from you:")
    print("    - The final prompt text. Nothing prints it unless you add a tap (shown above).")
    print("    - Retriever defaults: as_retriever() means similarity search with k=4 unless you")
    print("      pass search_kwargs. Here k matches by design; change TOP_K and check both.")
    print("    - Chunk size is in characters (length_function=len), not tokens.")
    print("    - StrOutputParser keeps only the text: token usage and the retrieved documents are")
    print("      gone unless you return them from the chain explicitly.")
    print(
        "    - Errors surface from deep inside the Runnable stack, several layers from your code."
    )
    print("  Rule of thumb: build it by hand once to know what each step does, then let a")
    print("  framework save you the wiring, and keep your evaluation (06.07) independent of it.")


if __name__ == "__main__":
    run_main(main)
