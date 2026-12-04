import re
from pathlib import Path
from types import ModuleType

import pytest

from common import SetupError
from common.docs import DOCS_DIR

PDF_DIR = DOCS_DIR / "pdf"


def test_sample_pdfs_are_committed():
    names = {p.name for p in PDF_DIR.glob("*.pdf")}
    assert {"warranty-policy.pdf", "scanned-store-receipt.pdf"} <= names
    for path in PDF_DIR.glob("*.pdf"):
        data = path.read_bytes()
        assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")


def test_markdown_loader_keeps_heading_paths_and_tables(lesson):
    m = lesson("main.py")
    docs, report = m.load_markdown(DOCS_DIR / "warranty-policy.md")
    assert {d.metadata.type for d in docs} == {"markdown"}
    assert docs[0].metadata.title == "Warranty Policy"
    sections = [d.metadata.section for d in docs]
    assert "Coverage periods by product" in sections
    table = next(d for d in docs if d.metadata.section == "Coverage periods by product")
    assert "Ridgeline 2P Tent | HP-TENT-2P | Lifetime | Poles covered for 5 years" in table.text
    assert "**" not in "".join(d.text for d in docs)
    assert report.removed["table border rows (|---|)"] == 1


def test_html_loader_removes_boilerplate(lesson):
    m = lesson("main.py")
    docs, report = m.load_html(DOCS_DIR / "spec-sheet-ridgeline-2p-tent.html")
    text = "\n".join(d.text for d in docs)
    assert report.removed["<nav>"] == 1 and report.removed["<footer>"] == 1
    assert "My Account" not in text and "All rights reserved" not in text
    assert "Floor dimensions | 218 x 132 cm" in text
    assert docs[0].metadata.title == "Spec Sheet: Ridgeline 2P Tent"
    assert any(d.metadata.section == "Weights and dimensions" for d in docs)


def test_pdf_loader_cleans_pages(lesson):
    m = lesson("main.py")
    docs, report, raw_pages, scanned = m.load_pdf(PDF_DIR / "warranty-policy.pdf")
    assert len(raw_pages) >= 2 and scanned == []
    assert [d.metadata.page for d in docs] == list(range(1, len(raw_pages) + 1))
    assert "Harbor & Pine Outfitters" in raw_pages[0]
    for doc in docs:
        assert not re.search(r"Page \d+ of \d+", doc.text)
        assert "Harbor & Pine Outfitters" not in doc.text.split("\n\n")
    assert report.removed["repeated header/footer lines"] >= 2 * len(raw_pages)
    assert "Lifetime" in "".join(d.text for d in docs)


def test_scanned_pdf_is_detected(lesson):
    m = lesson("main.py")
    docs, _, _, scanned = m.load_pdf(PDF_DIR / "scanned-store-receipt.pdf")
    assert scanned == [1] and docs == []


def test_lesson_cleaning_helpers(lesson):
    m = lesson("main.py")
    assert m.dehyphenate("infor-\nmation and HP-TENT-\n2P") == ("information and HP-TENT-\n2P", 1)
    text, joined = m.join_lines(
        "A long line that fills the width of the page nicely.\nend.\n- item"
    )
    assert text == "A long line that fills the width of the page nicely. end.\n\n- item"
    assert joined == 1


def test_main_runs_offline(lesson, capsys):
    lesson("main.py").main()
    out = capsys.readouterr().out
    assert "06.03" in out and "WARNING: scanned-store-receipt.pdf page 1" in out
    assert "markdown" in out and "html" in out and "pdf" in out


def test_main_without_pdfs_explains_the_fix(lesson, tmp_path: Path):
    with pytest.raises(SetupError, match="build_sample_pdfs"):
        lesson("main.py").main(docs_dir=tmp_path)


def test_strip_repeated_lines(exercises: ModuleType):
    pages = [
        "Harbor & Pine Outfitters\nWarranty Policy\nPage 1 of 3",
        "Harbor & Pine Outfitters\n  Coverage periods  \n\nPage 2 of 3",
        "Harbor & Pine Outfitters\nHow to file a claim\nPage 3 of 3",
    ]
    assert exercises.strip_repeated_lines(pages) == [
        "Warranty Policy",
        "Coverage periods",
        "How to file a claim",
    ]
    two = ["Header\nalpha\nshared", "Header\nbeta"]
    assert exercises.strip_repeated_lines(two) == ["alpha\nshared", "beta"]
    # "shared" is on 1 of 2 pages: 0.5 is not more than 0.5, so it stays. With 0.4, every
    # line is on more than 40% of the pages, so nothing is left.
    assert exercises.strip_repeated_lines(two, min_fraction=0.4) == ["", ""]
    assert exercises.strip_repeated_lines(["Only page\nPage 1 of 1"]) == ["Only page\nPage 1 of 1"]


def test_dehyphenate(exercises: ModuleType):
    f = exercises.dehyphenate
    assert f("an exam-\nple of text") == "an example of text"
    assert f("infor-  \n  mation") == "information"
    assert f("SKU HP-TENT-\n2P") == "SKU HP-TENT-\n2P"
    assert f("the Warranty-\nDesk") == "the Warranty-\nDesk"
    assert f("well-\nknown") == "wellknown"
    assert f("ride-share stays") == "ride-share stays"
    assert f("cost -\nfree") == "cost -\nfree"


def test_markdown_sections(exercises: ModuleType):
    text = """Intro before any heading.

# Warranty Policy

Overview text.

## Coverage periods

Poles: 5 years.

### Tents

Lifetime.
Second line.

## Empty section

## How to file a claim ##

```
# not a heading
```
#hashtag is body text
"""
    assert exercises.markdown_sections(text) == [
        ((), "Intro before any heading."),
        (("Warranty Policy",), "Overview text."),
        (("Warranty Policy", "Coverage periods"), "Poles: 5 years."),
        (("Warranty Policy", "Coverage periods", "Tents"), "Lifetime.\nSecond line."),
        (
            ("Warranty Policy", "How to file a claim"),
            "```\n# not a heading\n```\n#hashtag is body text",
        ),
    ]
    assert exercises.markdown_sections("# A\n### Deep\ntext") == [(("A", "Deep"), "text")]
    assert exercises.markdown_sections("") == []
