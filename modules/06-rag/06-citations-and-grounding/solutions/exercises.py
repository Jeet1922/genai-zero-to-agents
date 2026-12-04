"""Reference solutions for 06.06."""

import re
from collections.abc import Sequence

_CITE_GROUP = r"(?:\s*\[\d+(?:\s*,\s*\d+)*\])*"
SENTENCE_END = re.compile(r"[.!?]+[\"'”’)]*" + _CITE_GROUP + r"(?=\s|$)")
ONLY_CITATIONS = re.compile(r"^(?:\s*\[\d+(?:\s*,\s*\d+)*\])+\s*[.!?]?$")
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
BULLET = re.compile(r"^\s*(?:[-*•]+\s*|\d+[.)]\s+)")
ABBREVIATIONS = ("e.g.", "i.e.", "vs.", "u.s.")
QUOTE_MAP = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "‚": "'"})


def split_answer_sentences(text: str) -> list[str]:
    sentences: list[str] = []

    def add(piece: str) -> None:
        piece = piece.strip()
        if not piece:
            return
        if ONLY_CITATIONS.match(piece) and sentences:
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


def _citations(sentence: str) -> list[int]:
    return [int(n) for group in CITATION.findall(sentence) for n in group.split(",")]


def citation_report(answer: str, n_sources: int) -> dict[str, object]:
    sentences = split_answer_sentences(answer)
    invalid = sorted({n for s in sentences for n in _citations(s) if not 1 <= n <= n_sources})
    uncited = [s for s in sentences if not any(1 <= n <= n_sources for n in _citations(s))]
    coverage = (len(sentences) - len(uncited)) / len(sentences) if sentences else 0.0
    return {"coverage": coverage, "invalid": invalid, "uncited_sentences": uncited}


def _normalize(text: str) -> str:
    return " ".join(text.translate(QUOTE_MAP).split()).lower()


def verify_quotes(quotes: Sequence[str], sources: Sequence[str]) -> list[bool]:
    haystacks = [_normalize(s) for s in sources]
    results = []
    for quote in quotes:
        needle = _normalize(quote).strip("\"' ")
        results.append(bool(needle) and any(needle in h for h in haystacks))
    return results
