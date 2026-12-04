"""Reference solutions for 06.02."""

import re
from collections.abc import Sequence

SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])")
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def split_sentences(text: str) -> list[str]:
    sentences = []
    for line in text.splitlines():
        sentences += [s.strip() for s in SENTENCE_END.split(line) if s.strip()]
    return sentences


def pack(units: Sequence[str], max_words: int) -> list[str]:
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    chunks: list[str] = []
    buffer: list[str] = []
    for unit in units:
        words = unit.split()
        if not words:
            continue
        used = sum(len(u.split()) for u in buffer)
        if buffer and used + len(words) > max_words:
            chunks.append(" ".join(buffer))
            buffer = []
        if len(words) > max_words:
            chunks += [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]
            continue
        buffer.append(" ".join(words))
    if buffer:
        chunks.append(" ".join(buffer))
    return chunks


def heading_aware_chunks(markdown_text: str, doc_title: str, max_words: int) -> list[str]:
    chunks: list[str] = []
    stack: list[tuple[int, str]] = []
    paragraphs: list[str] = []
    lines: list[str] = []

    def breadcrumb() -> str:
        return " > ".join([doc_title, *(heading for _, heading in stack)])

    def end_paragraph() -> None:
        if lines:
            paragraphs.append(" ".join(lines))
            lines.clear()

    def end_section() -> None:
        end_paragraph()
        chunks.extend(f"{breadcrumb()}: {body}" for body in pack(paragraphs, max_words))
        paragraphs.clear()

    for raw in markdown_text.splitlines():
        line = raw.strip()
        match = HEADING.match(line)
        if match:
            end_section()
            level = len(match.group(1))
            if level == 1:
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2)))
        elif line:
            lines.append(line)
        else:
            end_paragraph()
    end_section()
    return chunks
