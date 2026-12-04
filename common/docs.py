"""Load the company document corpus and split it into retrievable passages.

Standard library only, so Module 05 can use it before Module 06 teaches loaders and chunking
in depth. HTML is reduced to text with html.parser, skipping <nav>, <footer>, <script>, <style>.
"""

import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from common.config import DATA_DIR

DOCS_DIR = DATA_DIR / "company-docs"
SKIP_TAGS = {"nav", "footer", "script", "style", "head"}
BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "tr", "div", "section", "article", "br", "table"}


@dataclass(frozen=True)
class Passage:
    """One retrievable piece of a document."""

    doc: str  # file name, e.g. "returns-policy.md"
    section: str  # nearest heading above the passage
    text: str
    id: str = field(default="")


@dataclass(frozen=True)
class QA:
    id: str
    question: str
    answer: str
    source_docs: list[str]
    source_quote: str
    type: str


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0
        self._heading = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIP_TAGS:
            self._skip += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")
            if tag in {"h1", "h2", "h3", "h4"}:
                self.parts.append("#" * int(tag[1]) + " ")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in "".join(parser.parts).splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def load_documents(folder: Path = DOCS_DIR) -> dict[str, str]:
    """{file name: plain text} for every .md and .html document (README.md excluded)."""
    docs = {}
    for path in sorted(folder.glob("*")):
        if path.suffix == ".md" and path.name != "README.md":
            docs[path.name] = path.read_text(encoding="utf-8")
        elif path.suffix == ".html":
            docs[path.name] = html_to_text(path.read_text(encoding="utf-8"))
    return docs


def split_passages(docs: dict[str, str], max_words: int = 120) -> list[Passage]:
    """Split on blank lines; keep each passage under the heading it belongs to; merge short
    paragraphs up to max_words. Module 06.02 compares better strategies."""
    passages: list[Passage] = []
    for name, text in docs.items():
        section = ""
        buffer: list[str] = []
        for block in re.split(r"\n\s*\n", text):
            block = block.strip()
            if not block:
                continue
            if block.startswith("#"):
                if buffer:
                    passages.append(Passage(name, section, " ".join(buffer)))
                    buffer = []
                first, _, rest = block.partition("\n")
                section = first.lstrip("# ").strip()
                block = rest.strip()
                if not block:
                    continue
            if buffer and len(" ".join(buffer).split()) + len(block.split()) > max_words:
                passages.append(Passage(name, section, " ".join(buffer)))
                buffer = []
            buffer.append(block)
        if buffer:
            passages.append(Passage(name, section, " ".join(buffer)))
    return [Passage(p.doc, p.section, p.text, f"{p.doc}#{i}") for i, p in enumerate(passages)]


def load_golden_qa(path: Path = DOCS_DIR / "golden_qa.jsonl") -> list[QA]:
    return [
        QA(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
