"""Generate the sample PDFs in data/company-docs/pdf/ used by lesson 06.03 (document loading).

Converts three existing company documents into multi-page PDFs and adds one page with no text
layer, which stands in for a scanned image. Standard library only: the PDF 1.4 objects
(catalog, page tree, fonts, pages, content streams, cross-reference table, trailer) are written
by hand, so the output is deterministic and needs no PDF library.

Run it with:
    uv run python scripts/build_sample_pdfs.py

Every converted page gets the same realistic boilerplate that real exported PDFs have: a header
line ("Harbor & Pine Outfitters") and a footer ("Page N of M"). Long words at the end of a line
are hyphenated ("informa-" / "tion"), as a typesetting tool would, so the lesson has real
cleaning work to do. The output is released under CC BY 4.0 with the rest of the course data.
"""

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import ClassVar

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "data" / "company-docs"
OUTPUT_DIR = DOCS_DIR / "pdf"

# source document -> output file
SOURCES = {
    "warranty-policy.md": "warranty-policy.pdf",
    "hr-travel-expense-policy.md": "hr-travel-expense-policy.pdf",
    "spec-sheet-ridgeline-2p-tent.html": "spec-sheet-ridgeline-2p-tent.pdf",
}
SCANNED_NAME = "scanned-store-receipt.pdf"

COMPANY = "Harbor & Pine Outfitters"
WRAP_CHARS = 90
LINES_PER_PAGE = 45
PAGE_WIDTH, PAGE_HEIGHT = 612, 792  # US Letter, in points (1/72 inch)
LEFT = 60
BODY_TOP = 718
LEADING = 14  # points between baselines
BODY_SIZE, HEADING_SIZE, BOILERPLATE_SIZE = 10, 12, 9

Line = tuple[str, str]  # (style, text) with style "heading", "body", or "blank"


# --- Source text -> styled lines -------------------------------------------------------------
def hyphenating_wrap(text: str, width: int = WRAP_CHARS, indent: str = "") -> list[str]:
    """Greedy word wrap that hyphenates long lowercase words which do not fit at a line end."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if len(candidate) <= width:
            line = candidate
            continue
        core = word.rstrip(",.;:")
        room = width - len(line) - 2  # the space before the piece and the hyphen after it
        if line and re.fullmatch(r"[a-z]{7,}", core) and room >= 2:
            cut = min(room, len(core) - 3)  # at least 2 letters before, 3 after the break
            if cut >= 2:
                lines.append(f"{line} {word[:cut]}-")
                line = indent + word[cut:]
                continue
        if line:
            lines.append(line)
        line = indent + word
    if line:
        lines.append(line)
    return lines


def strip_inline_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # [text](url) -> text
    return text.replace("**", "").replace("`", "")


def markdown_lines(markdown: str) -> tuple[str, list[Line]]:
    title = ""
    lines: list[Line] = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            lines.append(("blank", ""))
        elif heading := re.match(r"^#{1,6}\s+(.+)$", line):
            title = title or heading.group(1)
            lines += [("blank", ""), ("heading", strip_inline_markdown(heading.group(1)))]
        elif re.fullmatch(r"\|?[\s:|-]+\|?", line):  # table separator row |---|---|
            continue
        elif line.startswith("|"):
            cells = [strip_inline_markdown(c.strip()) for c in line.strip("|").split("|")]
            lines.append(("body", "   ".join(cells)))
        elif line.startswith("- "):
            text = "- " + strip_inline_markdown(line[2:])
            lines += [("body", part) for part in hyphenating_wrap(text, indent="  ")]
        else:
            lines += [("body", part) for part in hyphenating_wrap(strip_inline_markdown(line))]
    return title, lines


class _HtmlBlocks(HTMLParser):
    """Collect (tag, text) blocks from h1-h3, p, li, and table rows; skip nav and footer."""

    SKIP: ClassVar[set[str]] = {"nav", "footer", "head", "script", "style"}

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[tuple[str, str]] = []
        self._skip = 0
        self._tag = ""
        self._text: list[str] = []
        self._cells: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self._skip += 1
        elif tag in {"h1", "h2", "h3", "p", "li", "td", "th"}:
            self._tag, self._text = tag, []
        elif tag == "tr":
            self._cells = []

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif self._skip:
            return
        elif tag in {"td", "th"}:
            self._cells.append(" ".join("".join(self._text).split()))
        elif tag == "tr":
            self.blocks.append(("tr", "   ".join(self._cells)))
        elif tag == self._tag:
            self.blocks.append((tag, " ".join("".join(self._text).split())))
            self._tag = ""

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._text.append(data)


def html_lines(html: str) -> tuple[str, list[Line]]:
    parser = _HtmlBlocks()
    parser.feed(html)
    title = ""
    lines: list[Line] = []
    for tag, text in parser.blocks:
        if tag in {"h1", "h2", "h3"}:
            title = title or text
            lines += [("blank", ""), ("heading", text)]
        elif tag == "li":
            lines += [("body", part) for part in hyphenating_wrap("- " + text, indent="  ")]
        elif tag == "tr":
            lines.append(("body", text))
        else:
            lines += [("blank", "")] + [("body", part) for part in hyphenating_wrap(text)]
    return title, lines


# --- Styled lines -> pages -> PDF bytes ------------------------------------------------------
def paginate(lines: list[Line]) -> list[list[Line]]:
    pages: list[list[Line]] = [[]]
    for style, text in lines:
        page = pages[-1]
        if style == "blank" and (not page or page[-1][0] == "blank"):
            continue  # no blank line at the top of a page or twice in a row
        # Do not leave a heading alone at the bottom of a page.
        if len(page) >= LINES_PER_PAGE or (style == "heading" and len(page) >= LINES_PER_PAGE - 2):
            pages.append([])
            if style == "blank":
                continue
        pages[-1].append((style, text))
    return [page for page in pages if any(style != "blank" for style, _ in page)]


def pdf_string(text: str) -> str:
    """A PDF literal string: backslashes and parentheses must be escaped."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"({escaped})"


def page_stream(lines: list[Line], number: int, total: int) -> bytes:
    ops = [
        f"BT /F1 {BOILERPLATE_SIZE} Tf {LEFT} 752 Td {pdf_string(COMPANY)} Tj ET",
        f"0.5 w {LEFT} 744 m {PAGE_WIDTH - LEFT} 744 l S",  # rule under the header
        f"BT {LEADING} TL {LEFT} {BODY_TOP} Td",
    ]
    for style, text in lines:
        if style == "heading":
            ops.append(f"/F2 {HEADING_SIZE} Tf {pdf_string(text)} Tj T*")
        elif style == "body":
            ops.append(f"/F1 {BODY_SIZE} Tf {pdf_string(text)} Tj T*")
        else:
            ops.append("T*")
    ops.append("ET")
    footer = f"Page {number} of {total}"
    ops.append(f"BT /F1 {BOILERPLATE_SIZE} Tf 282 40 Td {pdf_string(footer)} Tj ET")
    return "\n".join(ops).encode("latin-1", errors="replace")


def scanned_stream() -> bytes:
    """Only vector shapes, no text operators: like a scanned receipt, there is no text layer."""
    ops = ["0.92 g 120 260 372 460 re f", "0.6 g"]
    widths = [300, 180, 250] * 5  # 15 grey bars stand in for lines of printed text
    ops += [f"150 {y} {w} 6 re f" for y, w in zip(range(660, 300, -24), widths, strict=True)]
    return "\n".join(ops).encode("ascii")


def stream_object(data: bytes) -> bytes:
    return b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"


def build_pdf(title: str, streams: list[bytes], with_fonts: bool = True) -> bytes:
    """Assemble a PDF 1.4 file. Object numbers: 1 catalog, 2 page tree, 3 and 4 fonts,
    5 document info, then a (page, content stream) pair per page."""
    page_ids = [6 + 2 * i for i in range(len(streams))]
    resources = "<< /Font << /F1 3 0 R /F2 4 0 R >> >>" if with_fonts else "<< >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{i} 0 R' for i in page_ids)}] "
        f"/Count {len(page_ids)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        f"<< /Title {pdf_string(title)} /Author {pdf_string(COMPANY)} "
        f"/Producer (scripts/build_sample_pdfs.py) >>".encode("latin-1"),
    ]
    for page_id, stream in zip(page_ids, streams, strict=True):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
            f"/Resources {resources} /Contents {page_id + 1} 0 R >>".encode()
        )
        objects.append(stream_object(stream))

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")  # binary comment marks the file as binary
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    # Each cross-reference entry is exactly 20 bytes: 10-digit offset, generation, flag, EOL.
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 5 0 R >>\n".encode()
    out += f"startxref\n{xref_at}\n%%EOF\n".encode()
    return bytes(out)


def check_pdf(data: bytes) -> None:
    """Sanity-check the structure: header, trailer, and every xref offset points at its object."""
    if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
        raise ValueError("missing %PDF header or %%EOF marker")
    xref_at = int(data.rsplit(b"startxref", 1)[1].split()[0])
    lines = data[xref_at:].split(b"\n")
    count = int(lines[1].split()[1])
    for number in range(1, count):
        offset = int(lines[2 + number][:10])
        if not data[offset:].startswith(f"{number} 0 obj".encode()):
            raise ValueError(f"xref entry for object {number} points to the wrong byte")


def convert(source: Path) -> tuple[bytes, int]:
    text = source.read_text(encoding="utf-8")
    title, lines = markdown_lines(text) if source.suffix == ".md" else html_lines(text)
    pages = paginate(lines)
    streams = [page_stream(page, i, len(pages)) for i, page in enumerate(pages, start=1)]
    return build_pdf(title or source.stem, streams), len(pages)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for source_name, output_name in SOURCES.items():
        data, pages = convert(DOCS_DIR / source_name)
        check_pdf(data)
        (OUTPUT_DIR / output_name).write_bytes(data)
        print(f"wrote {output_name}: {pages} pages, {len(data):,} bytes (from {source_name})")
    scanned = build_pdf("Store receipt (scanned)", [scanned_stream()], with_fonts=False)
    check_pdf(scanned)
    (OUTPUT_DIR / SCANNED_NAME).write_bytes(scanned)
    print(f"wrote {SCANNED_NAME}: 1 page with no text layer, {len(scanned):,} bytes")


if __name__ == "__main__":
    main()
