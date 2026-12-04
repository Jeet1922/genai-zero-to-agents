"""06.06: Citations and grounding: make every sentence point at its source, then check it.

Retrieves the top 4 passages per question, numbers them [1]..[4], and asks for an answer in
which every sentence ends with the source numbers that support it, or the exact refusal
"I don't know based on the documents." when the sources do not say. Then it checks the
answers in code, with no second model:

  1. citation coverage: share of answer sentences with at least one valid citation
  2. invalid citations: numbers that point at no source ([7] when there are 4)
  3. lexical support: share of a cited sentence's content words found in its cited sources;
     below 0.5 is flagged "possibly unsupported"
  4. refusal detection

It compares a naive prompt with a grounded prompt on 10 golden questions (including the 4
unanswerable and 2 conflict questions), prints one grounded answer with its sources and the
per-sentence support check, and runs a "quote-first" variant whose quotes are verified
verbatim against the sources.

Run it with:
    uv run python modules/06-rag/06-citations-and-grounding/main.py
"""

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypedDict

from common import run_main
from common.docs import QA, Passage, load_documents, load_golden_qa, split_passages
from common.llm import EmbeddingProvider, LLMProvider, Message, get_embedder, get_provider
from common.retrieval import DenseIndex
from common.utils import banner, show, step, table

TOP_K = 4
REFUSAL = "I don't know based on the documents."
SUPPORT_THRESHOLD = 0.5
# 4 answerable (lookup, lookup, table, multi_doc), 2 conflict, 4 unanswerable: 20 LLM calls,
# plus 2 for the quote-first variant.
QUESTION_IDS = ["q01", "q07", "q23", "q28", "q34", "q35", "q37", "q38", "q39", "q40"]
QUOTE_FIRST_IDS = ["q01", "q07"]
MAX_TOKENS = 180
QUOTE_FIRST_MAX_TOKENS = 240

NAIVE_PROMPT = (
    "Answer the question using the context.\n\nContext:\n{context}\n\nQuestion: {question}"
)

# The grounded prompt turns "answer well" into rules that code can check afterwards. Each rule
# maps to one check below: citations -> coverage and invalid numbers, "only the sources" ->
# lexical support, the exact refusal sentence -> refusal detection by string match.
GROUNDED_SYSTEM = f"""You answer questions using ONLY the numbered sources you are given.
Rules:
1. End every sentence with the number of the source that supports it, in square brackets, like [1] or [2][3].
2. Use only facts stated in the sources. Do not add outside knowledge.
3. If the sources do not contain the answer, reply with exactly: {REFUSAL}
4. If sources conflict, prefer the most recently updated source and say so.
5. Answer in at most 4 short sentences."""

QUOTE_FIRST_SYSTEM = (
    GROUNDED_SYSTEM
    + """
6. Before answering, copy word for word the sentence or sentences from the sources that support the answer.
Use exactly this format:
Quotes:
"<exact sentence from a source>" [n]
Answer:
<your answer, with citations>"""
)

USER_TEMPLATE = "Sources:\n\n{sources}\n\nQuestion: {question}"

_STOPWORD_LIST = """
    a about after all also am an and any are as at be been before being but by can could did
    do does doing for from get got had has have having how i if in into is it its just me
    more my no not now of on once only or other our out over own so some such than that the
    their them then there these they this those through to too under until up us very was we
    were what when where which while who why will with would you your yours
    """
STOPWORDS = frozenset(_STOPWORD_LIST.split())
WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")  # keeps "7.50" and "2.5" whole
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_CITE_GROUP = r"(?:\s*\[\d+(?:\s*,\s*\d+)*\])*"
SENTENCE_END = re.compile(r"[.!?]+[\"'”’)]*" + _CITE_GROUP + r"(?=\s|$)")
ONLY_CITATIONS = re.compile(r"^(?:\s*\[\d+(?:\s*,\s*\d+)*\])+\s*[.!?]?$")
BULLET = re.compile(r"^\s*(?:[-*•]+\s*|\d+[.)]\s+)")
ABBREVIATIONS = ("e.g.", "i.e.", "vs.", "u.s.")
UPDATED = re.compile(r"Last updated:\s*([A-Z][a-z]+ \d{1,2}, \d{4})")
REFUSAL_LIKE = re.compile(
    r"i don't know|i do not know|no information|"
    r"(?:context|sources?|documents?) (?:does|do) not (?:mention|say|provide|contain|specify)|"
    r"not (?:mentioned|specified|provided|stated) in|(?:cannot|can't|unable to) (?:find|answer|determine)",
    re.IGNORECASE,
)
RECENCY = re.compile(r"updated|recent|newer|latest|supersede|overrid|replace", re.IGNORECASE)
_QUOTE_MAP = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "‚": "'", "`": "'"})


# ---------------------------------------------------------------------------------------------
# Checks: plain string processing, so they are fast, free, and deterministic
# ---------------------------------------------------------------------------------------------
def split_answer_sentences(text: str) -> list[str]:
    """Split an answer into sentences, keeping each sentence's trailing citations with it.

    "Returns take 60 days. [1] Pro members get 90 [2]." -> ["Returns take 60 days. [1]",
    "Pro members get 90 [2]."]. Newlines and bullets also separate sentences; "$7.50",
    "e.g." and "U.S." do not end one.
    """
    sentences: list[str] = []

    def add(piece: str) -> None:
        piece = piece.strip()
        if not piece:
            return
        if ONLY_CITATIONS.match(piece) and sentences:  # "[2]" on its own belongs to the last one
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)

    for raw in text.splitlines():
        line = BULLET.sub("", raw).strip()
        start = 0
        for match in SENTENCE_END.finditer(line):
            before = line[start : match.start() + 1].lower()
            if match.group() == "." and before.endswith(ABBREVIATIONS):
                continue
            add(line[start : match.end()])
            start = match.end()
        add(line[start:])
    return sentences


def citations_in(sentence: str) -> list[int]:
    """[1] -> [1]; [2][3] -> [2, 3]; [1, 4] -> [1, 4]."""
    return [int(n) for group in CITATION.findall(sentence) for n in group.split(",")]


def strip_citations(sentence: str) -> str:
    return CITATION.sub("", sentence).strip()


class CitationReport(TypedDict):
    coverage: float  # share of sentences with at least one valid citation
    invalid: list[int]  # distinct cited numbers outside 1..n_sources
    uncited_sentences: list[str]  # sentences without a valid citation


def citation_report(answer: str, n_sources: int) -> CitationReport:
    """Coverage = share of sentences with at least one citation in 1..n_sources."""
    sentences = split_answer_sentences(answer)
    invalid = sorted({n for s in sentences for n in citations_in(s) if not 1 <= n <= n_sources})
    uncited = [s for s in sentences if not any(1 <= n <= n_sources for n in citations_in(s))]
    coverage = (len(sentences) - len(uncited)) / len(sentences) if sentences else 0.0
    return {"coverage": coverage, "invalid": invalid, "uncited_sentences": uncited}


def content_words(text: str) -> set[str]:
    """Lowercase words minus stopwords, with a crude plural fold ("days" -> "day")."""
    words = set()
    for word in WORD.findall(text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.add(word)
    return words


def support_score(sentence: str, cited_sources: Sequence[str]) -> float:
    """Share of the sentence's content words that appear in the sources it cites.

    This is a LEXICAL check: it catches a sentence that talks about things its sources never
    mention ("Students get 15% off [2]" when source 2 is about tent poles), which is the most
    common way a cited answer still hallucinates. It cannot catch a sentence that reuses the
    source's words with the meaning flipped ("is not covered" vs. "is covered"), and it can
    flag a correct paraphrase. Treat a low score as "a human or a judge model should look",
    not as proof. Module 12 adds model-based faithfulness checks.
    """
    wanted = content_words(strip_citations(sentence))
    if not wanted:
        return 1.0
    available: set[str] = set()
    for source in cited_sources:
        available |= content_words(source)
    return len(wanted & available) / len(wanted)


def is_refusal(answer: str) -> bool:
    """The exact refusal sentence, or a common way of saying the same thing."""
    text = answer.translate(_QUOTE_MAP)
    return REFUSAL.lower() in text.lower() or bool(REFUSAL_LIKE.search(text))


def normalize_for_match(text: str) -> str:
    return " ".join(text.translate(_QUOTE_MAP).split()).lower()


def verify_quotes(quotes: Sequence[str], sources: Sequence[str]) -> list[bool]:
    """True for each quote that appears verbatim (after normalization) in one source."""
    haystacks = [normalize_for_match(s) for s in sources]
    results = []
    for quote in quotes:
        needle = normalize_for_match(quote).strip("\"' ")
        results.append(bool(needle) and any(needle in h for h in haystacks))
    return results


def parse_quote_first(reply: str) -> tuple[list[str], str]:
    """Split a quote-first reply into (quotes, answer)."""
    marker = re.search(r"^\s*\**answer\**\s*:\**", reply, re.IGNORECASE | re.MULTILINE)
    quote_part, answer = (
        (reply[: marker.start()], reply[marker.end() :].strip()) if marker else (reply, reply)
    )
    quotes = re.findall(r"[\"“]([^\"“”]+)[\"”]", quote_part.translate(_QUOTE_MAP))
    return [q.strip() for q in quotes if q.strip()], answer


# ---------------------------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------------------------
def source_text(passage: Passage) -> str:
    return f"{passage.section}: {passage.text}" if passage.section else passage.text


def format_sources(passages: Sequence[Passage], updated: dict[str, str]) -> str:
    """Number the sources and give each one its document and date.

    The date matters for rule 4: a passage from the middle of a document no longer carries
    the "Last updated" line, so the model cannot prefer the newer policy unless the header
    tells it which one is newer. Metadata in the source header is part of retrieval design.
    """
    blocks = []
    for n, p in enumerate(passages, start=1):
        date = f" (last updated {updated[p.doc]})" if p.doc in updated else ""
        blocks.append(f"[{n}] {p.doc}{date}\n{source_text(p)}")
    return "\n\n".join(blocks)


@dataclass
class Caller:
    llm: LLMProvider
    calls: int = 0
    seconds: float = 0.0

    def ask(self, messages: list[Message], max_tokens: int) -> str:
        start = time.perf_counter()
        reply = self.llm.chat(messages, temperature=0, max_tokens=max_tokens).content
        self.calls += 1
        self.seconds += time.perf_counter() - start
        return reply.strip()


@dataclass
class SentenceCheck:
    sentence: str
    cited: list[int]
    support: float | None  # None: no valid citation, nothing to check against


@dataclass
class AnswerCheck:
    answer: str
    refused: bool
    coverage: float
    invalid: list[int]
    sentences: list[SentenceCheck] = field(default_factory=list)

    @property
    def flagged(self) -> int:
        return sum(s.support is not None and s.support < SUPPORT_THRESHOLD for s in self.sentences)

    @property
    def checked(self) -> int:
        return sum(s.support is not None for s in self.sentences)


def check_answer(answer: str, sources: Sequence[Passage]) -> AnswerCheck:
    """Run all four checks on one answer."""
    report = citation_report(answer, len(sources))
    sentences = []
    for sentence in split_answer_sentences(answer):
        cited = [n for n in citations_in(sentence) if 1 <= n <= len(sources)]
        support = support_score(sentence, [source_text(sources[n - 1]) for n in cited])
        sentences.append(SentenceCheck(sentence, cited, support if cited else None))
    return AnswerCheck(
        answer=answer,
        refused=is_refusal(answer),
        coverage=report["coverage"],
        invalid=report["invalid"],
        sentences=sentences,
    )


def short(text: str, width: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def print_wrapped(text: str, indent: str = "    ", width: int = 88) -> None:
    line = indent
    for word in text.split():
        if len(line) + len(word) + 1 > width and line.strip():
            print(line.rstrip())
            line = indent
        line += word + " "
    if line.strip():
        print(line.rstrip())


def main(provider: LLMProvider | None = None, embedder: EmbeddingProvider | None = None) -> None:
    banner("06.06 Citations and grounding")
    caller = Caller(provider or get_provider())

    step(1, f"Retrieve the top {TOP_K} passages for each question")
    docs = load_documents()
    updated = {name: m.group(1) for name, text in docs.items() if (m := UPDATED.search(text))}
    passages = split_passages(docs)
    embedder = embedder or get_embedder("sentence-transformers")
    index = DenseIndex(embedder, passages)
    golden = {qa.id: qa for qa in load_golden_qa()}
    questions: list[QA] = [golden[qid] for qid in QUESTION_IDS]
    sources = {qa.id: [h.passage for h in index.search(qa.question, TOP_K)] for qa in questions}
    show("passages", len(passages))
    show("documents with a date", f"{len(updated)}/{len(docs)}")
    show("chat model", f"{caller.llm.name} / {caller.llm.model}")
    show("questions", ", ".join(f"{qa.id} ({qa.type})" for qa in questions))
    show("LLM call budget", f"{2 * len(questions)} + {len(QUOTE_FIRST_IDS)} quote-first")

    step(2, "Ask every question with a naive prompt and a grounded prompt")
    answers: dict[str, dict[str, str]] = {"naive": {}, "grounded": {}}
    for qa in questions:
        srcs = sources[qa.id]
        context = "\n\n".join(source_text(p) for p in srcs)
        answers["naive"][qa.id] = caller.ask(
            [Message.user(NAIVE_PROMPT.format(context=context, question=qa.question))], MAX_TOKENS
        )
        answers["grounded"][qa.id] = caller.ask(
            [
                Message.system(GROUNDED_SYSTEM),
                Message.user(
                    USER_TEMPLATE.format(
                        sources=format_sources(srcs, updated), question=qa.question
                    )
                ),
            ],
            MAX_TOKENS,
        )
        print(f"  {qa.id} done", flush=True)
    show("LLM calls so far", caller.calls)

    step(3, "Check every answer: refusals, citations, lexical support")
    checks = {
        prompt: {qa.id: check_answer(answers[prompt][qa.id], sources[qa.id]) for qa in questions}
        for prompt in answers
    }
    unanswerable = [qa for qa in questions if qa.type == "unanswerable"]
    answerable = [qa for qa in questions if qa.type != "unanswerable"]
    conflicts = [qa for qa in questions if qa.type == "conflict"]
    rows = []
    for prompt, by_id in checks.items():
        answered = [by_id[qa.id] for qa in answerable if not by_id[qa.id].refused]
        coverage = sum(c.coverage for c in answered) / len(answered) if answered else 0.0
        rows.append(
            [
                prompt,
                f"{sum(not by_id[qa.id].refused for qa in unanswerable)}/{len(unanswerable)}",
                f"{sum(by_id[qa.id].refused for qa in answerable)}/{len(answerable)}",
                f"{coverage:.0%}",
                sum(len(c.invalid) for c in by_id.values()),
                f"{sum(c.flagged for c in by_id.values())}/{sum(c.checked for c in by_id.values())}",
                f"{sum(bool(RECENCY.search(by_id[qa.id].answer)) for qa in conflicts)}/{len(conflicts)}",
            ]
        )
    table(
        [
            "prompt",
            "answered unanswerable",
            "refused answerable",
            "citation coverage",
            "invalid cites",
            "flagged/checked",
            "conflict: recency",
        ],
        rows,
    )
    print("  answered unanswerable = a hallucination proxy: the documents do not say, so any")
    print("  answer was invented. Coverage is averaged over answerable questions it answered.")
    print(f"  flagged = cited sentences with lexical support below {SUPPORT_THRESHOLD}.")

    step(4, "One grounded answer, sentence by sentence")
    grounded = checks["grounded"]
    shown = next(
        (qa for qa in conflicts + answerable if not grounded[qa.id].refused), answerable[0]
    )
    print(f"  {shown.id} ({shown.type}): {shown.question}\n")
    print("  Sources:")
    for n, p in enumerate(sources[shown.id], start=1):
        date = f", last updated {updated[p.doc]}" if p.doc in updated else ""
        print(f"    [{n}] {p.doc}{date}")
        print_wrapped(short(source_text(p), 240), indent="        ")
    print("\n  Grounded answer:")
    print_wrapped(grounded[shown.id].answer)
    print()
    table(
        ["#", "sentence", "cites", "support", "verdict"],
        [
            [
                i,
                short(s.sentence, 44),
                ",".join(map(str, s.cited)) or "-",
                "-" if s.support is None else f"{s.support:.2f}",
                "no valid citation"
                if s.support is None
                else ("possibly unsupported" if s.support < SUPPORT_THRESHOLD else "ok"),
            ]
            for i, s in enumerate(grounded[shown.id].sentences, start=1)
        ],
    )
    print("\n  The naive answer to the same question, for contrast:")
    print_wrapped(short(answers["naive"][shown.id], 400))

    step(5, "Quote-first: copy the evidence, then answer, then verify the quotes in code")
    # Asking for the quote first makes the model commit to evidence before it writes the
    # answer. Unlike a citation number, a quote can be checked mechanically: it is either in
    # the source or it is not. A fabricated "quote" is a hallucination you can catch for free.
    total_quotes = total_verified = 0
    for qid in QUOTE_FIRST_IDS:
        qa, srcs = golden[qid], sources[qid]
        reply = caller.ask(
            [
                Message.system(QUOTE_FIRST_SYSTEM),
                Message.user(
                    USER_TEMPLATE.format(
                        sources=format_sources(srcs, updated), question=qa.question
                    )
                ),
            ],
            QUOTE_FIRST_MAX_TOKENS,
        )
        quotes, answer = parse_quote_first(reply)
        verified = verify_quotes(quotes, [source_text(p) for p in srcs])
        total_quotes += len(quotes)
        total_verified += sum(verified)
        print(f"\n  {qa.id}: {qa.question}")
        if not quotes:
            print("    (no quotes found in the reply: the model ignored the format)")
        for quote, ok in zip(quotes, verified, strict=True):
            print(f'    [{"verbatim" if ok else "NOT FOUND"}] "{short(quote, 72)}"')
        report = citation_report(answer, len(srcs))
        print(f"    answer: {short(answer, 120)}")
        print(f"    answer citation coverage: {report['coverage']:.0%}")
    print()
    show("quotes verified verbatim", f"{total_verified}/{total_quotes}")
    show("LLM calls in total", caller.calls)
    show("LLM time in total", f"{caller.seconds:.1f} s")


if __name__ == "__main__":
    run_main(main)
