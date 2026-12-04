"""06.03: Document loading: Markdown, HTML, and PDF into one Document type with metadata.

Writes one loader per format and makes them all return the same `Document` (text plus
metadata: source, type, title, page, section):
  - Markdown with markdown-it-py: parse to tokens, keep headings, paragraphs, list items, and
    table rows, and record the heading path of every section.
  - HTML with BeautifulSoup: remove nav, footer, script, and style, then read headings,
    paragraphs, list items, and table rows (cells joined with " | ").
  - PDF with pypdf: extract text page by page, remove header and footer lines that repeat on
    most pages, rejoin words hyphenated at line ends, and join lines back into paragraphs.
For each format it shows character counts before and after cleaning, a sample, the metadata,
and what was removed. It compares the BeautifulSoup loader with common.docs.html_to_text,
shows what happens to the same table in each format, and flags PDF pages with no text layer
(scanned images that need OCR). No model is used.

Run it with:
    uv run python modules/06-rag/03-document-loading/main.py
(The sample PDFs come from `uv run python scripts/build_sample_pdfs.py` and are committed.)
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common import SetupError, exit_missing, run_main
from common.docs import DOCS_DIR, html_to_text
from common.utils import banner, show, step, table

try:
    from bs4 import BeautifulSoup
    from markdown_it import MarkdownIt
    from pypdf import PdfReader
except ImportError as exc:
    exit_missing(exc, "rag")

REMOVE_HTML_TAGS = ["nav", "footer", "script", "style"]
HTML_BLOCKS = ["h1", "h2", "h3", "h4", "p", "li", "tr"]
REPEATED_LINE_FRACTION = 0.5  # a line on more than half of the pages is boilerplate
MIN_PAGE_CHARS = 20  # fewer characters than this: probably a scanned image, not text
SAMPLE_MD = "warranty-policy.md"
SAMPLE_HTML = "spec-sheet-ridgeline-2p-tent.html"
SAMPLE_PDF = "warranty-policy.pdf"


@dataclass(frozen=True)
class Metadata:
    source: str  # file name
    type: str  # "markdown", "html", or "pdf"
    title: str
    page: int | None = None  # 1-based page number (PDF only)
    section: str = ""  # heading path, e.g. "Coverage periods by product" or "A > B"


@dataclass(frozen=True)
class Document:
    """The one shape every loader returns, whatever the file format was.

    Chunking, embedding, and citing all work on Documents, so adding a new format later means
    writing one loader and nothing else. Metadata travels with each chunk: it is how an
    answer can cite "warranty-policy.pdf, page 2" and how a search can filter by type.
    """

    text: str
    metadata: Metadata


@dataclass
class LoadReport:
    """What a loader did, for the before/after comparison."""

    raw_chars: int
    removed: Counter[str] = field(default_factory=Counter)
    examples: list[str] = field(default_factory=list)


def total_chars(docs: Sequence[Document]) -> int:
    return sum(len(d.text) for d in docs)


def squash(text: str) -> str:
    return " ".join(text.split())


# --- Markdown --------------------------------------------------------------------------------
def inline_text(token: Any) -> str:
    """Plain text of an inline token: keep text and code, drop ** and link syntax."""
    if not token.children:
        return str(token.content)
    parts = []
    for child in token.children:
        if child.type in ("text", "code_inline"):
            parts.append(child.content)
        elif child.type in ("softbreak", "hardbreak"):
            parts.append(" ")
    return squash("".join(parts))


def load_markdown(path: Path) -> tuple[list[Document], LoadReport]:
    """One Document per section, with the heading path as metadata.

    markdown-it-py turns Markdown into a flat list of tokens: heading_open, inline,
    heading_close, paragraph_open, inline, ... The text lives in the `inline` tokens; the
    *_open tokens tell us what kind of block it belongs to. Tables are not part of the
    CommonMark standard, so the table rule must be enabled explicitly.
    """
    raw = path.read_text(encoding="utf-8")
    tokens = MarkdownIt("commonmark").enable("table").parse(raw)
    report = LoadReport(len(raw))
    report.removed["heading marks (#)"] = len(re.findall(r"^#+ ", raw, flags=re.M))
    report.removed["bold marks (**)"] = raw.count("**") // 2
    report.removed["table border rows (|---|)"] = len(re.findall(r"^\|[-:| ]+\|$", raw, flags=re.M))
    report.removed["links (URL dropped)"] = len(re.findall(r"\]\([^)]*\)", raw))

    title = path.stem
    headings: list[tuple[int, str]] = []
    blocks: list[str] = []
    docs: list[Document] = []
    row: list[str] = []
    list_depth = 0

    def flush() -> None:
        if blocks:
            section = " > ".join(h for level, h in headings if level > 1)
            docs.append(
                Document("\n".join(blocks), Metadata(path.name, "markdown", title, None, section))
            )
            blocks.clear()

    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            flush()
            level, text = int(token.tag[1]), inline_text(tokens[i + 1])
            if level == 1 and title == path.stem:
                title = text
            while headings and headings[-1][0] >= level:  # a new ## closes the previous ##/###
                headings.pop()
            headings.append((level, text))
        elif token.type in ("bullet_list_open", "ordered_list_open"):
            list_depth += 1
        elif token.type in ("bullet_list_close", "ordered_list_close"):
            list_depth -= 1
        elif token.type == "inline" and tokens[i - 1].type == "paragraph_open":
            blocks.append(("- " if list_depth else "") + inline_text(token))
        elif token.type == "tr_open":
            row = []
        elif token.type in ("th_open", "td_open"):
            row.append(inline_text(tokens[i + 1]))
        elif token.type == "tr_close":
            blocks.append(" | ".join(row))
        elif token.type in ("fence", "code_block"):
            blocks.append(token.content.strip())
    flush()
    return docs, report


# --- HTML ------------------------------------------------------------------------------------
def load_html(path: Path) -> tuple[list[Document], LoadReport]:
    """One Document per section. Boilerplate (navigation, footer, scripts) is removed first,
    because it repeats on every page of a website and would match many unrelated queries."""
    raw = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw, "html.parser")
    report = LoadReport(len(raw))
    title_tag = soup.find("h1") or soup.title
    title = squash(title_tag.get_text()) if title_tag else path.stem

    # Collect the outermost boilerplate elements first, then delete them (and their children).
    boilerplate = [
        t for t in soup.find_all(REMOVE_HTML_TAGS) if t.find_parent(REMOVE_HTML_TAGS) is None
    ]
    for tag in boilerplate:
        report.removed[f"<{tag.name}>"] += 1
        report.examples.append(f"<{tag.name}> {squash(tag.get_text(' '))[:70]}")
        tag.decompose()

    headings: list[tuple[int, str]] = []
    blocks: list[str] = []
    docs: list[Document] = []

    def flush() -> None:
        if blocks:
            section = " > ".join(h for level, h in headings if level > 1)
            docs.append(
                Document("\n".join(blocks), Metadata(path.name, "html", title, None, section))
            )
            blocks.clear()

    for element in soup.find_all(HTML_BLOCKS):
        if element.find_parent(["li", "tr", "p"]) is not None:
            continue  # nested inside a block we already read as a whole
        name = element.name
        if name in ("h1", "h2", "h3", "h4"):
            flush()
            level = int(name[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, squash(element.get_text())))
        elif name == "tr":
            cells = [squash(cell.get_text()) for cell in element.find_all(["th", "td"])]
            blocks.append(" | ".join(cells))
        else:
            # get_text() without a separator keeps "policy</a>." as "policy." (no stray space)
            text = squash(element.get_text())
            if text:
                blocks.append(("- " if name == "li" else "") + text)
    flush()
    return docs, report


# --- PDF -------------------------------------------------------------------------------------
def boilerplate_key(line: str) -> str:
    """Digits become '#', so "Page 1 of 3" and "Page 2 of 3" count as the same line."""
    return re.sub(r"\d+", "#", line.strip())


def strip_repeated_lines(
    pages: Sequence[str], min_fraction: float = REPEATED_LINE_FRACTION
) -> tuple[list[str], set[str]]:
    """Remove lines that appear on more than `min_fraction` of the pages (headers, footers).

    Every page of an exported PDF repeats the same header and footer. Left in, they are
    noise in every chunk, and "Harbor & Pine Outfitters" would match every query a little.
    """
    if len(pages) < 2:
        return [p.strip() for p in pages], set()
    on_pages = Counter(
        key
        for page in pages
        for key in {boilerplate_key(line) for line in page.splitlines() if line.strip()}
    )
    repeated = {key for key, n in on_pages.items() if n / len(pages) > min_fraction}
    cleaned = [
        "\n".join(
            line.strip() for line in page.splitlines() if boilerplate_key(line) not in repeated
        )
        for page in pages
    ]
    return cleaned, repeated


LINE_END_HYPHEN = re.compile(r"([a-z])-[ \t]*\n[ \t]*([a-z])")


def dehyphenate(text: str) -> tuple[str, int]:
    """Rejoin words split across lines ("informa-" + "tion"). Only lowercase-hyphen-newline-
    lowercase is joined, so codes like "HP-TENT-" + "2P" keep their hyphen."""
    return LINE_END_HYPHEN.subn(r"\1\2", text)


def join_lines(text: str, width: int | None = None) -> tuple[str, int]:
    """Turn the visual lines of a PDF page back into paragraphs.

    A PDF stores positioned lines, not paragraphs, so this is a set of rules of thumb:
      - a line much shorter than a full line (`width`, default: the longest line) ends its
        paragraph, because the text stopped before the margin;
      - a line starting with "- " or "1. " starts a new list item;
      - a short line with no closing punctuation looks like a heading or a table row, so it
        becomes a paragraph of its own.
    Returns (text, number of line breaks that were joined).
    """
    lines = [line.strip() for line in text.splitlines()]
    full = width or max((len(line) for line in lines), default=0)
    paragraphs: list[list[str]] = [[]]
    for line in lines:
        if not line:
            paragraphs.append([])
            continue
        short = len(line) < 0.75 * full
        heading_like = short and line[0].isupper() and not re.search(r"[.!?:;,]$", line)
        if heading_like or re.match(r"^(- |\d+\. )", line):
            paragraphs.append([])
        paragraphs[-1].append(line)
        if short:
            paragraphs.append([])
    kept = [p for p in paragraphs if p]
    return "\n\n".join(" ".join(p) for p in kept), sum(len(p) - 1 for p in kept)


def load_pdf(path: Path) -> tuple[list[Document], LoadReport, list[str], list[int]]:
    """One Document per page. Returns (documents, report, raw page texts, scanned page numbers)."""
    reader = PdfReader(str(path))
    raw_pages = [page.extract_text() or "" for page in reader.pages]
    report = LoadReport(sum(len(p) for p in raw_pages))
    info_title = reader.metadata.title if reader.metadata is not None else None
    title = str(info_title) if info_title else path.stem

    # A page with (almost) no extractable text is usually an image of text: a scan or a photo.
    scanned = [n for n, text in enumerate(raw_pages, start=1) if len(text.strip()) < MIN_PAGE_CHARS]

    pages, repeated = strip_repeated_lines(raw_pages)
    for page in raw_pages:
        for line in page.splitlines():
            if line.strip() and boilerplate_key(line) in repeated:
                report.removed["repeated header/footer lines"] += 1
                if line.strip() not in report.examples:
                    report.examples.append(line.strip())

    docs = []
    for number, text in enumerate(pages, start=1):
        if number in scanned:
            continue
        # Measure the full line width before rejoining hyphenated words makes some lines longer.
        width = max((len(line) for line in text.splitlines()), default=0)
        text, joined = dehyphenate(text)
        report.removed["line-end hyphens rejoined"] += joined
        text, joined = join_lines(text, width)
        report.removed["line breaks inside paragraphs"] += joined
        docs.append(Document(text, Metadata(path.name, "pdf", title, number, "")))
    return docs, report, raw_pages, scanned


# --- Output ----------------------------------------------------------------------------------
def describe(docs: Sequence[Document], report: LoadReport, sample_chars: int = 260) -> None:
    show("documents produced", len(docs))
    show("characters raw -> clean", f"{report.raw_chars:,} -> {total_chars(docs):,}")
    for what, count in report.removed.items():
        if count:
            show(f"  removed: {what}", count)
    for example in report.examples[:3]:
        show("  removed text", example[:80])
    sample = next((d for d in docs if len(d.text) > 120), docs[0])
    show("sample metadata", sample.metadata)
    print("  sample text:")
    for line in sample.text[:sample_chars].splitlines():
        print(f"    {line}")


def load_any(path: Path) -> list[Document]:
    if path.suffix == ".md":
        return load_markdown(path)[0]
    if path.suffix == ".html":
        return load_html(path)[0]
    return load_pdf(path)[0]


def main(docs_dir: Path = DOCS_DIR) -> None:
    banner("06.03 Document loading")
    pdf_dir = docs_dir / "pdf"
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        raise SetupError(
            problem=f"No sample PDFs found in {pdf_dir}.",
            fix="Create them with: uv run python scripts/build_sample_pdfs.py",
        )

    step(1, f"Markdown with markdown-it-py: {SAMPLE_MD}")
    md_docs, md_report = load_markdown(docs_dir / SAMPLE_MD)
    describe(md_docs, md_report)
    table(
        ["section (heading path)", "chars"],
        [[d.metadata.section or "(text under the title)", len(d.text)] for d in md_docs[:6]],
    )

    step(2, f"HTML with BeautifulSoup: {SAMPLE_HTML}")
    html_docs, html_report = load_html(docs_dir / SAMPLE_HTML)
    describe(html_docs, html_report)

    step(3, "BeautifulSoup loader vs common.docs.html_to_text (standard library)")
    raw_html = (docs_dir / SAMPLE_HTML).read_text(encoding="utf-8")
    stdlib_text = html_to_text(raw_html)
    bs_text = "\n".join(d.text for d in html_docs)
    show("html_to_text characters", f"{len(stdlib_text):,}")
    show("BeautifulSoup characters", f"{len(bs_text):,}")

    def comparable(line: str) -> str:
        return squash(line.replace("|", " ").lstrip("#- ")).lower()

    bs_lines = {comparable(line) for line in bs_text.splitlines()}
    # Headings are not lost: the BeautifulSoup loader moves them into metadata.
    bs_lines |= {comparable(html_docs[0].metadata.title)}
    bs_lines |= {comparable(h) for d in html_docs for h in d.metadata.section.split(" > ")}
    stdlib_lines = [line for line in stdlib_text.splitlines() if line.strip()]
    only_stdlib = [line for line in stdlib_lines if comparable(line) not in bs_lines]
    show("html_to_text lines missing from BS", len(only_stdlib))
    for line in only_stdlib[:3]:
        show("  e.g.", line[:70])
    show("a table row, html_to_text", next((x for x in stdlib_lines if "Floor area" in x), "-"))
    show(
        "same row, BeautifulSoup", next((x for x in bs_text.splitlines() if "Floor area" in x), "-")
    )
    print(
        "  Both drop the navigation and footer. html_to_text returns one string with headings"
        "\n  inline; the BeautifulSoup loader returns one Document per section and keeps each"
        "\n  heading path as metadata, ready for chunking and citing."
    )

    step(4, f"PDF with pypdf: {SAMPLE_PDF}")
    pdf_docs, pdf_report, raw_pages, _ = load_pdf(pdf_dir / SAMPLE_PDF)
    show("pages", len(raw_pages))
    print("  page 1 as extracted (first 6 lines):")
    for line in raw_pages[0].splitlines()[:6]:
        print(f"    {line}")
    print("  page 1 last 2 lines:")
    for line in raw_pages[0].splitlines()[-2:]:
        print(f"    {line}")
    hyphenated = next(
        (
            line
            for page in raw_pages
            for line in page.splitlines()
            if re.search(r"[a-z]-\s*$", line)
        ),
        "",
    )
    if hyphenated:
        show("a hyphenated line end", f"...{hyphenated.strip()[-50:]}")
    describe(pdf_docs, pdf_report)

    step(5, "One table, three formats: the warranty coverage periods")
    md_row = next(
        (line for d in md_docs for line in d.text.splitlines() if "HP-TENT-2P" in line), "-"
    )
    pdf_row = next(
        (line for page in raw_pages for line in page.splitlines() if "HP-TENT-2P" in line), "-"
    )
    html_row = next(
        (line for d in html_docs for line in d.text.splitlines() if "Floor dimensions" in line), "-"
    )
    show("Markdown (markdown-it cells)", md_row)
    show("HTML (BeautifulSoup cells)", html_row)
    show("PDF (pypdf text)", pdf_row)
    print(
        "  Markdown and HTML tables have explicit cells, so ' | ' keeps the columns apart. A PDF"
        "\n  only has positioned text: the cell boundaries are gone, and a row reads as one string."
        "\n  For table-heavy PDFs, use a layout-aware extractor or the source document instead."
    )

    step(6, "Scanned pages: no text layer means nothing to extract")
    rows = []
    for path in pdf_paths:
        _, _, raw, scanned = load_pdf(path)
        rows.append([path.name, len(raw), sum(len(p.strip()) for p in raw), scanned or "-"])
        for number in scanned:
            print(
                f"  WARNING: {path.name} page {number} has fewer than {MIN_PAGE_CHARS} characters of"
                "\n  text. It is probably a scanned image: run OCR on it before indexing, or it will"
                "\n  silently be missing from search results."
            )
    table(["pdf", "pages", "text chars", "pages without text"], rows)

    step(7, "Load the whole folder into one list of Documents")
    paths = sorted(
        p for p in docs_dir.glob("*") if p.suffix in (".md", ".html") and p.name != "README.md"
    )
    paths += pdf_paths
    everything = [doc for path in paths for doc in load_any(path)]
    by_type: dict[str, list[Document]] = {}
    for doc in everything:
        by_type.setdefault(doc.metadata.type, []).append(doc)
    table(
        ["type", "files", "documents", "characters"],
        [
            [kind, len({d.metadata.source for d in docs}), len(docs), f"{total_chars(docs):,}"]
            for kind, docs in sorted(by_type.items())
        ],
    )
    show("total documents", len(everything))
    print("  Every format now has the same shape: text plus source, type, title, page, section.")


if __name__ == "__main__":
    run_main(main)
