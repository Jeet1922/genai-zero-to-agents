# 06.03 — Loading PDF, HTML, and Markdown
> Prerequisites: [06.02](../02-chunking-strategies/README.md) | Time: 1 h | Requires: local
> Library versions: pypdf 7.2.0, beautifulsoup4 4.15.0, markdown-it-py 4.3.0

## Learning Objectives

You will be able to:

1. Explain what a PDF file contains (positioned text-drawing instructions, not paragraphs) and why text extraction from it is lossy.
2. Clean extracted PDF text: remove repeated headers and footers, rejoin words hyphenated at line ends, and rebuild paragraphs, and compute each step by hand on a small example.
3. Strip boilerplate from HTML and read its headings, paragraphs, lists, and tables with BeautifulSoup.
4. Parse Markdown into tokens with markdown-it-py and record the heading path of every section.
5. Make every loader return one `Document` type with the metadata a citation needs (source, type, title, page, section), and detect scanned pages that need OCR.

## Connecting to What You Know

This is the "extract" step of an ETL pipeline. Data arrives in several formats, each with its
own quirks, and you write one adapter per format that converts it into a single internal
schema. After that point, nothing downstream cares where a record came from. Here the formats
are Markdown, HTML, and PDF, the internal schema is `Document(text, metadata)`, and downstream
is the chunker from 06.02 and the prompt builder from 06.01. As with any ETL job, most of the
work is in cleaning, and the bugs are silent: a header repeated on every page, or a page with
no text at all, does not raise an exception. It just makes search worse.

## The Big Idea (Plain English)

Think of three ways a company might hand you its handbook. Markdown is the author's typed
manuscript with clear markings: "this is a heading", "this is a list". HTML is the same text
published on the intranet, wrapped in the website's menu bar, footer, and cookie banner, which
appear on every page. PDF is a photocopy-ready print layout: the printer was told "put these
letters at this spot on the page in this font", and nothing more. It never knew which lines
formed a paragraph or which bold line was a heading.

Loading means getting the plain words and their structure back from each. From the manuscript
it is easy: read the markings. From the web page you first throw away the menu and footer, then
read the markings the page still has. From the print layout you have to guess: two lines next
to each other are probably the same paragraph, a short line probably ends one, a line that
appears at the top of every page is probably a running header, and "informa-" at the end of a
line followed by "tion" is probably one word. If the "PDF" is actually a photo of a page, there
are no letters to read at all until someone runs character recognition on the picture.

Where the analogy breaks down: a person can look at a printed page and see columns, tables, and
headings at a glance. The loader sees only a list of strings and positions, in the order the
file happened to draw them, which is not always reading order. Every rule in this lesson is a
heuristic that works on these sample files and can fail on others.

## Where You've Seen This

- **Enterprise search and RAG products** ingest SharePoint pages, wikis, PDFs, and slide decks; their ingestion settings list one parser per file type.
- **Invoice and receipt processing** runs OCR on scanned pages before any text can be searched.
- **Web crawlers for search engines** strip navigation and footers ("boilerplate removal") so that every page is not indexed with the same menu text.
- **Static site and docs tools** parse Markdown into tokens to build tables of contents and per-section anchors, the same structure this lesson keeps as metadata.

## How It Actually Works

### The problem: the same fact, three very different files

Step 5 of the run looks up the same table row in each format:

| format | what the loader gets for the Ridgeline tent row |
|---|---|
| Markdown (markdown-it-py cells) | `Ridgeline 2P Tent \| HP-TENT-2P \| Lifetime \| Poles covered for 5 years` |
| PDF (pypdf text) | `Ridgeline 2P Tent   HP-TENT-2P   Lifetime   Poles covered for 5 years` |

The Markdown table has explicit cells, so the loader can join them with ` | ` and the column
boundaries survive. The PDF has only text placed on a page; the "cells" are just gaps between
strings. Here the gap happens to be three spaces, because the sample generator wrote it that
way. In a real exported PDF each cell is usually drawn separately at its own x position, and
the extractor may return the cells on separate lines, merged, or in column order. And the
HTML spec sheet, before cleaning, is 3,947 characters and after cleaning 2,419: the 1,528
removed characters (39%) are markup, navigation, the footer, and headings (which move into
metadata). Without a loader per format, the chunker receives noise, broken tables,
and text without any record of where it came from.

### What a PDF actually is

A PDF is a **page description**: a set of numbered objects (a catalog, a page tree, fonts, one
content stream per page), a cross-reference table giving the byte offset of every object, and a
trailer pointing at the catalog. `scripts/build_sample_pdfs.py` writes all of this by hand with
the standard library, so you can read every byte. The text of a page lives in its **content
stream**, a little program of drawing operators. Here is the start of page 1 of
`data/company-docs/pdf/warranty-policy.pdf`:

```text
BT /F1 9 Tf 60 752 Td (Harbor & Pine Outfitters) Tj ET
0.5 w 60 744 m 552 744 l S
BT 14 TL 60 718 Td
/F2 12 Tf (Warranty Policy) Tj T*
T*
/F1 10 Tf (Last updated: February 10, 2026) Tj T*
T*
/F1 10 Tf (Harbor & Pine Outfitters designs its own gear and stands behind it. This policy explains) Tj T*
/F1 10 Tf (what our warranty covers, how long coverage lasts for each product, and how to file a) Tj T*
```

What each operator does:

- **`BT` / `ET`:** begin and end a text object. Everything between them is text drawing.
- **`/F1 9 Tf`:** select font resource F1 (Helvetica here) at 9 points. F2 is Helvetica-Bold.
- **`60 752 Td`:** move the text position to x = 60, y = 752 points from the bottom-left corner of the page (1 point = 1/72 inch; the page is 612 × 792).
- **`(...) Tj`:** draw this string at the current position. Backslashes and parentheses inside the string are escaped.
- **`14 TL`** sets the line spacing (leading) to 14 points, and **`T*`** moves to the start of the next line.
- **`0.5 w 60 744 m 552 744 l S`:** draw a 0.5-point line from (60, 744) to (552, 744): the rule under the header. Not text at all.

Notice what is *missing*. There is no "paragraph", no "heading", no "table", no "header". The
heading is only a bold font at 12 points. The paragraph is four separate strings drawn on four
lines; the line breaks were chosen by the generator's word wrap at 90 characters, not by the
author. The running header "Harbor & Pine Outfitters" is just a string drawn at the top of every
page. A text extractor such as pypdf runs these operators, collects the strings, and inserts a
line break when the position moves to a new line. It returns lines, and everything else must be
inferred.

```mermaid
flowchart LR
    CS["content stream<br/>BT ... (text) Tj T* ... ET"] --> X["pypdf extract_text()<br/>one string per page,<br/>one line per drawn line"]
    X --> SC{"fewer than 20<br/>characters?"}
    SC -- yes --> OCR["flag: scanned page,<br/>needs OCR, skip"]
    SC -- no --> RL["strip_repeated_lines<br/>headers and footers"]
    RL --> DH["dehyphenate<br/>st- / epped -> stepped"]
    DH --> JL["join_lines<br/>lines -> paragraphs"]
    JL --> D["Document(text,<br/>source, page)"]
```

*What to notice:* every box after extraction is a guess about structure that the PDF never
stored; only the page number is known for certain.

### Why PDF extraction is lossy

- **Reading order.** The extractor returns text in drawing order. In this lesson's generated PDFs that matches reading order. In real files it often does not: two-column layouts, sidebars, captions, and footnotes can come out interleaved or in the wrong sequence.
- **Hyphenation.** Typesetting splits long words at line ends. Extraction gives "st-" on one line and "epped" on the next, and an embedding model sees two non-words. Step 4 found one: "a buckle that cracks without being st-".
- **Headers and footers.** "Harbor & Pine Outfitters" and "Page 1 of 3" appear on every page and would end up inside many chunks, adding the same words to every vector.
- **Tables.** Cells are positioned strings; the grid is gone (step 5).
- **Fonts and encodings.** A string is a sequence of character codes interpreted through a font. These samples use standard fonts with a standard encoding, so the codes map straight to letters. Files with embedded subset fonts need a mapping table back to Unicode; when it is missing or wrong, extraction returns garbage or nothing.
- **Scanned pages.** A scan is an image. The page has no text operators at all, so there is nothing to extract. `scanned-store-receipt.pdf` was generated with only filled rectangles (`re f`) to stand in for printed lines, and step 6 reports 0 text characters. Such pages need **OCR** (optical character recognition), a model that reads characters from pixels, before indexing.

### Cleaning step 1: remove repeated lines

The rule in `strip_repeated_lines()`: normalize each line by stripping whitespace and replacing
every run of digits with `#`, so "Page 1 of 3" and "Page 2 of 3" both become "Page # of #".
Count on how many pages each normalized line appears (each page counted once). A line that
appears on more than half of the pages is boilerplate and is removed everywhere.

repeated(line) ⇔ pages_containing(key(line)) / total_pages > 0.5

Worked example, three short pages:

| page | lines |
|---|---|
| 1 | Harbor & Pine Outfitters / Warranty Policy / Tents are covered for life. / Page 1 of 3 |
| 2 | Harbor & Pine Outfitters / Poles are covered for 5 years. / Page 2 of 3 |
| 3 | Harbor & Pine Outfitters / File a claim at the Warranty Desk. / Page 3 of 3 |

| normalized key | pages | fraction | removed? |
|---|---|---|---|
| `Harbor & Pine Outfitters` | 3 | 3/3 = 1.00 | yes |
| `Page # of #` | 3 | 3/3 = 1.00 | yes |
| `Warranty Policy` | 1 | 1/3 = 0.33 | no |
| `Poles are covered for # years.` | 1 | 0.33 | no |
| each other body line | 1 | 0.33 | no |

Result: page 1 keeps "Warranty Policy" and "Tents are covered for life.", and pages 2 and 3
keep one body line each. On the real warranty PDF the run removed exactly these 6 lines
(3 headers and 3 footers). The body line "Harbor & Pine Outfitters designs its own gear..."
survives, because the comparison is on whole lines, not substrings. Two limits follow from the
rule: with one page there is nothing to compare, and with two pages a line on one of them has a
fraction of exactly 0.5, which is not more than 0.5, so it is kept.

### Cleaning step 2: rejoin hyphenated words

The regular expression `([a-z])-[ \t]*\n[ \t]*([a-z])` matches a lowercase letter, a hyphen, the
line break (with optional spaces around it), and a lowercase letter, and replaces all of it with
the two letters.

| extracted text | matches? | result | correct? |
|---|---|---|---|
| `without being st-` / `epped on` | yes (t, e) | `without being stepped on` | yes |
| `HP-TENT-` / `2P` | no: `T` before the hyphen is uppercase, `2` after is a digit | unchanged | yes, the product code keeps its hyphen |
| `Warranty-` / `Desk` | no: `D` is uppercase | unchanged | yes, a proper name |
| `well-` / `known` | yes (l, k) | `wellknown` | **no**: a real compound loses its hyphen |

The rule cannot tell a typesetting hyphen from a real one, so it is a trade-off: it fixes the
common case (long lowercase words) and protects codes and names. The run rejoined 8 hyphenated
words in the warranty PDF. A dictionary check ("is `stepped` a word? is `wellknown`?") would fix
the last row at the cost of a word list.

### Cleaning step 3: rebuild paragraphs

`join_lines()` turns the visual lines of a page back into paragraphs with three rules of thumb.
Let `full` be the length of the longest line on the page:

- A line shorter than 0.75 × `full` ends its paragraph: the text stopped before the right margin.
- A line starting with `- ` or `1. ` starts a new paragraph (a list item).
- A short line that starts with an uppercase letter and does not end in `. ! ? : ; ,` looks like a heading or a table row and becomes a paragraph of its own.

Worked example (character counts in brackets; the longest line is 70, so the threshold is 52.5):

| line | length | short? | rule applied | paragraph |
|---|---|---|---|---|
| Warranty Policy | 15 | yes | heading-like | P1 |
| Last updated: February 10, 2026 | 31 | yes | heading-like (no closing punctuation) | P2 |
| Harbor & Pine designs ... This policy | 68 | no | continue | P3 |
| explains what our warranty ... and how to | 70 | no | continue | P3 |
| file a claim. | 13 | yes | starts lowercase, so not heading-like; ends P3 | P3 |
| - Tents are covered for life. | 29 | yes | list item | P4 |
| Ridgeline 2P Tent   HP-TENT-2P   Lifetime | 41 | yes | heading-like | P5 |

The two line breaks inside P3 were joined, so lines of 68, 70, and 13 characters became one paragraph.
The function returns the number of joins, which is how the run counts "35 line breaks inside
paragraphs" for the warranty PDF. The rules are imperfect in visible ways: the date line and
the table row are treated like headings. They only need to be good enough that chunk
boundaries in 06.02 fall between paragraphs rather than in the middle of them.

### HTML: remove boilerplate, then read the blocks

HTML does have structure (`<h2>`, `<p>`, `<li>`, `<tr>`), so the problem is mostly what to
throw away. `load_html()` parses the page with BeautifulSoup, finds the outermost `<nav>`,
`<footer>`, `<script>`, and `<style>` elements, and deletes them with `decompose()`. On the
Ridgeline spec sheet that removed one `<nav>` ("Home Shop Help Center My Account") and one
`<footer>` ("Copyright 2026 Harbor & Pine Outfitters. All rights reserved. Privacy ...").
Left in, those words would be in a chunk of every one of the 10 HTML pages, and a question
mentioning "privacy" or "account" would match all of them a little.

Then it walks `h1` to `h4`, `p`, `li`, and `tr` elements in document order, skipping any element
nested inside a `li`, `tr`, or `p` it already read. A heading starts a new `Document` and updates
the heading path, a table row becomes its cells joined with ` | `, and a list item gets a `- `
prefix. Step 3 compares it with `common.docs.html_to_text`, the standard-library version used in
Module 05: 2,682 characters against 2,427, and no line of the older output is missing from the
new one. The 255-character difference is mostly headings, which the BeautifulSoup loader moves
into metadata instead of the text, and the leading ` | ` that `html_to_text` puts before the
first cell (`| Floor area | 2.9 square meters` against `Floor area | 2.9 square meters`).

### Markdown: structure from tokens

Markdown is the easy case, but parsing it with regular expressions breaks on code blocks, lists,
and tables. markdown-it-py turns a document into a flat list of **tokens**. A heading followed
by a paragraph becomes:

```text
heading_open (tag h2)  ->  inline "Coverage periods by product"  ->  heading_close
paragraph_open         ->  inline "Every product is covered ..."  ->  paragraph_close
table_open, thead_open, tr_open, th_open, inline "Product", th_close, ...
```

The text is in the `inline` tokens; the `*_open` token before it says what kind of block it is.
`load_markdown()` keeps a stack of open headings, the same idea as 06.02's breadcrumbs: a new
`##` pops any `##` or `###` above it. Two details matter. Tables are not part of the CommonMark
standard, so the parser needs `MarkdownIt("commonmark").enable("table")`, or a table comes back
as one paragraph of pipes. And a line starting with `#` inside a fenced code block is code, not a
heading; a token parser knows that, a line-based regex does not. On `warranty-policy.md` the
loader produced 10 sections, going from 5,568 to 5,186 characters by dropping 10 heading
markers, 7 pairs of `**`, and 1 table border row.

### Precise definition: one Document type with metadata

```mermaid
classDiagram
    class Document {
        text: str
        metadata: Metadata
    }
    class Metadata {
        source: str
        type: str
        title: str
        page: int | None
        section: str
    }
    Document --> Metadata
    load_markdown ..> Document : one per section
    load_html ..> Document : one per section
    load_pdf ..> Document : one per page
```

*What to notice:* Markdown and HTML documents know their section but not a page; PDF documents
know their page but not their section, because the PDF never stored one.

Why each field earns its place:

- **source:** the file name, for citations ("warranty-policy.pdf") and for re-indexing one file when it changes.
- **type:** lets a search filter by format, and lets you measure retrieval quality per format.
- **title:** the document's own title, from the first `<h1>` or `#` heading, or the PDF's `/Title` entry (written by `build_pdf()` in the document info dictionary).
- **page:** 1-based, PDF only. The citation a user can check in a viewer: "page 2".
- **section:** the heading path, such as "Coverage periods by product". It becomes 06.02's breadcrumb and 06.01's `doc > section` source header.

Step 7 loads the whole folder: 10 HTML files into 104 documents, 20 Markdown files into 217,
and 3 text PDFs into 8 page documents (3 + 3 + 2 pages; the scanned receipt's page is skipped),
329 in total, all with the same shape.

### Why it is designed this way

- **Why a library per format?** Markdown tables, nested HTML, and PDF content streams each have edge cases that hand-written regular expressions get wrong. The libraries handle the format; the lesson's code decides what to keep.
- **Why one Document per section or page, not per file?** It keeps the metadata exact. A chunk cut from a section Document inherits that section; a chunk from a whole-file string would have to rediscover it.
- **Why remove boilerplate before chunking?** Text that appears in every document adds the same component to every vector and makes all chunks look a little alike.
- **Why heuristics for PDF?** The structure is not in the file. The alternatives are layout analysis (use x and y positions, font sizes, and gaps), a model trained on page images, or going back to the source document. All are more work; heuristics are the baseline you measure them against.

### Variants and related ideas

- **Layout-aware PDF extraction:** uses positions and font sizes to detect columns, headings, and table cells. pypdf offers a layout mode; dedicated tools go further.
- **OCR** for scanned pages, and vision-language models that read a page image directly and output Markdown.
- **Readability-style extraction** for HTML: score blocks by text density to find the main article without knowing the site's tags.
- **Office formats** (word processor files, slides, spreadsheets) have their own structure and their own loaders; the target `Document` shape stays the same.
- **Source-first loading:** when a PDF was exported from Markdown or HTML you control, index the source instead (step 5's advice for table-heavy PDFs).

### Failure modes and limits

- **Silent empty pages.** A scanned page extracts to an empty string with no error. Recognise it by counting characters per page, as step 6 does, and route it to OCR.
- **Reading order scrambled** in multi-column PDFs: sentences from two columns interleave. Recognise it by reading a few extracted pages before indexing a new document source.
- **Over-eager boilerplate removal:** a real line that happens to repeat on most pages (a product name in every page heading) is deleted.
- **Hyphen rules removing real hyphens** ("wellknown") or missing typesetting hyphens before uppercase words.
- **Boilerplate tags that are not `<nav>` or `<footer>`:** many sites use `<div class="menu">`. The removal list must match the site.
- **When not to parse at all:** if the content exists in a structured source (a database, the original Markdown), load that and skip the PDF.

### Check your understanding

1. A 4-page PDF has "Confidential" on pages 1, 2, and 3, and "Draft" on pages 1 and 2. With the 0.5 threshold, which are removed?

<details><summary>Answer</summary>

"Confidential" is on 3/4 = 0.75 > 0.5 of the pages, so it is removed. "Draft" is on 2/4 = 0.5, which is not more than 0.5, so it is kept.

</details>

2. What does the de-hyphenation rule do to "re-\nturn", "SEV-\n2", and "self-\nservice"?

<details><summary>Answer</summary>

"re-\nturn" becomes "return" (lowercase on both sides). "SEV-\n2" is unchanged (uppercase before, digit after). "self-\nservice" becomes "selfservice", which is wrong: a real compound loses its hyphen.

</details>

3. Why does a PDF Document have a page number but no section, while a Markdown Document has a section but no page?

<details><summary>Answer</summary>

A PDF stores pages and positioned text, so the page is certain, but headings are only bold strings with no marker. Markdown marks headings explicitly but has no concept of pages.

</details>

4. In the HTML comparison, the BeautifulSoup output was 255 characters shorter than `html_to_text`, yet no line was missing. Where did the characters go?

<details><summary>Answer</summary>

Mostly into metadata: the BeautifulSoup loader stores headings as the title and section path instead of in the text. It also drops the leading " | " that `html_to_text` puts before each table row.

</details>

5. A PDF page extracts to 4 characters. What is the likely cause, and what should the loader do?

<details><summary>Answer</summary>

It is probably a scanned image with no text layer (or only a stray page number). The loader should flag it and send it to OCR instead of indexing it, because otherwise its content is silently missing from search.

</details>

## Code Walkthrough

- **`Metadata` and `Document`:** frozen dataclasses with `source`, `type`, `title`, `page`, `section`. Every loader returns `list[Document]` plus a `LoadReport` of what it removed.
- **`load_markdown()`:** `MarkdownIt("commonmark").enable("table").parse(raw)`, then one pass over the tokens with a heading stack and a `flush()` that emits a Document per section. `inline_text()` keeps `text` and `code_inline` children and drops `**` and link URLs.
- **`load_html()`:** `BeautifulSoup(raw, "html.parser")`, outermost boilerplate tags collected and `decompose()`d, then `find_all(HTML_BLOCKS)` in document order with the same heading stack.
- **`boilerplate_key()` and `strip_repeated_lines()`:** digit runs become `#`; lines on more than `REPEATED_LINE_FRACTION` of the pages are removed.
- **`dehyphenate()`:** `LINE_END_HYPHEN.subn()`, which also returns how many words were rejoined.
- **`join_lines()`:** the three paragraph rules. `load_pdf()` measures the line width before de-hyphenation makes some lines longer.
- **`load_pdf()`:** `PdfReader(path)`, `page.extract_text()` per page, scanned-page detection (`MIN_PAGE_CHARS = 20`), cleaning, one Document per page with `page=number`.
- **`main()`:** steps 1 to 7; it raises a `SetupError` with the fix (`scripts/build_sample_pdfs.py`) if the sample PDFs are missing.

## Run It

```bash
uv run python modules/06-rag/03-document-loading/main.py
```

The sample PDFs are committed. To regenerate them: `uv run python scripts/build_sample_pdfs.py`.

Output (captured in CI on a 4-core CPU, in the run that used Ollama qwen2.5:1.5b, a smaller
model than the course default qwen2.5:3b, and all-MiniLM-L6-v2 for the other lessons; this
lesson uses no model; trimmed, `...` marks dropped lines):

```text
[Step 1] Markdown with markdown-it-py: warranty-policy.md
------------------------------------------------------------------------
  documents produced           10
  characters raw -> clean      5,568 -> 5,186
    removed: heading marks (#) 10
    removed: bold marks (**)   7
    removed: table border rows (|---|) 1
  sample metadata              Metadata(source='warranty-policy.md', type='markdown', title='Warranty Policy', page=None, section='')
  ...
  section (heading path)            chars
  --------------------------------  -----
  (text under the title)            386
  What the warranty covers          290
  What the warranty does not cover  493
  Coverage periods by product       895
  How to file a claim               651
  Repair first, then replace        485

[Step 2] HTML with BeautifulSoup: spec-sheet-ridgeline-2p-tent.html
------------------------------------------------------------------------
  documents produced           9
  characters raw -> clean      3,947 -> 2,419
    removed: <nav>             1
    removed: <footer>          1
    removed text               <nav> Home Shop Help Center My Account
    removed text               <footer> Copyright 2026 Harbor & Pine Outfitters. All rights reserved. Privacy 
  sample metadata              Metadata(source='spec-sheet-ridgeline-2p-tent.html', type='html', title='Spec Sheet: Ridgeline 2P Tent', page=None, section='Overview')
  ...

[Step 3] BeautifulSoup loader vs common.docs.html_to_text (standard library)
------------------------------------------------------------------------
  html_to_text characters      2,682
  BeautifulSoup characters     2,427
  html_to_text lines missing from BS 0
  a table row, html_to_text    | Floor area | 2.9 square meters
  same row, BeautifulSoup      Floor area | 2.9 square meters
  ...

[Step 4] PDF with pypdf: warranty-policy.pdf
------------------------------------------------------------------------
  pages                        3
  page 1 as extracted (first 6 lines):
    Harbor & Pine Outfitters
    Warranty Policy
    Last updated: February 10, 2026
    Harbor & Pine Outfitters designs its own gear and stands behind it. This policy explains
    what our warranty covers, how long coverage lasts for each product, and how to file a
    claim. A warranty is different from a return: a return is about whether you want to keep
  page 1 last 2 lines:
    of the owner.
    Page 1 of 3
  a hyphenated line end        ...embrane, or a buckle that cracks without being st-
  documents produced           3
  characters raw -> clean      5,570 -> 5,459
    removed: repeated header/footer lines 6
    removed: line-end hyphens rejoined 8
    removed: line breaks inside paragraphs 35
    removed text               Harbor & Pine Outfitters
    removed text               Page 1 of 3
    removed text               Page 2 of 3
  sample metadata              Metadata(source='warranty-policy.pdf', type='pdf', title='Warranty Policy', page=1, section='')
  ...

[Step 5] One table, three formats: the warranty coverage periods
------------------------------------------------------------------------
  Markdown (markdown-it cells) Ridgeline 2P Tent | HP-TENT-2P | Lifetime | Poles covered for 5 years
  HTML (BeautifulSoup cells)   Floor dimensions | 218 x 132 cm
  PDF (pypdf text)             Ridgeline 2P Tent   HP-TENT-2P   Lifetime   Poles covered for 5 years
  ...

[Step 6] Scanned pages: no text layer means nothing to extract
------------------------------------------------------------------------
  WARNING: scanned-store-receipt.pdf page 1 has fewer than 20 characters of
  text. It is probably a scanned image: run OCR on it before indexing, or it will
  silently be missing from search results.
  pdf                               pages  text chars  pages without text
  --------------------------------  -----  ----------  ------------------
  hr-travel-expense-policy.pdf      3      3956        -
  scanned-store-receipt.pdf         1      0           [1]
  spec-sheet-ridgeline-2p-tent.pdf  2      2676        -
  warranty-policy.pdf               3      5570        -

[Step 7] Load the whole folder into one list of Documents
------------------------------------------------------------------------
  type      files  documents  characters
  --------  -----  ---------  ----------
  html      10     104        26,584
  markdown  20     217        76,693
  pdf       3      8          11,966
  total documents              329
  Every format now has the same shape: text plus source, type, title, page, section.
```

The HTML row in step 5 comes from a different document (the tent spec sheet has a dimensions
table, not the warranty table); it is there to show HTML cells joined the same way.

## Experiment

1. Set `REPEATED_LINE_FRACTION` to 0.9 and rerun step 4. Do the headers and footers still go? Then try a 2-page PDF (`spec-sheet-ridgeline-2p-tent.pdf` as `SAMPLE_PDF`) and explain the result with the 0.5 rule.
2. Remove `.enable("table")` in `load_markdown()` and look at the "Coverage periods by product" section. What happened to the table?
3. Remove `"footer"` from `REMOVE_HTML_TAGS`. How many characters does the spec sheet gain, and which words would now be in every HTML document?
4. Change the 0.75 threshold in `join_lines()` to 0.5 and to 0.95. How does the "line breaks inside paragraphs" count change, and do any paragraphs merge wrongly?
5. Run 06.02's heading-aware chunker on the PDF Documents instead of the Markdown. What does it produce, given that PDF Documents have no headings?

## Exercises

Open `exercises.py`.

1. **Easy:** `strip_repeated_lines(pages, min_fraction)`: remove lines that repeat on more than `min_fraction` of the pages, with digits normalized to `#`.
2. **Medium:** `dehyphenate(text)`: rejoin lowercase-hyphen-newline-lowercase, and leave codes and capitalized words alone.
3. **Hard:** `markdown_sections(text)`: (heading path, body) pairs from a heading stack, treating lines inside fenced code blocks as body text.

```bash
uv run pytest modules/06-rag/03-document-loading --target=exercises
```

## Common Pitfalls

- **Indexing without looking.** Print a few extracted pages of every new document source. Scrambled order and stray headers are obvious to a human and invisible to tests.
- **Ignoring empty pages.** A scanned page produces no error and no text. Count characters per page and alert.
- **Keeping navigation and footers.** The same menu text in every chunk makes unrelated chunks look similar.
- **Dropping metadata.** Without `source`, `page`, and `section`, a RAG answer cannot cite anything a user can check.
- **Parsing Markdown with line regexes.** `#` inside code blocks and tables without the table extension break it. Use a token parser.
- **Trusting PDF tables.** Cell boundaries are gone. Prefer the source document or a layout-aware extractor for table-heavy files.

## Industry Reality Check

- **Established:** one loader per format into a common document schema; boilerplate removal for HTML; per-page metadata for PDFs; OCR for scanned documents.
- **Emerging:** vision-language models that convert page images straight to Markdown, preserving tables and headings, and layout models that recover reading order.
- **Likely hype:** "drop any PDF in and it just works". Extraction quality varies widely by file, and many RAG quality problems trace back to the loader, not the model.

## Key Takeaways

- A PDF stores positioned text-drawing operators (`BT`, `Tf`, `Td`, `Tj`, `ET`), not paragraphs, headings, or tables; extraction returns lines and the rest is inferred.
- PDF cleaning is heuristics: remove lines on more than half the pages, rejoin lowercase hyphenation, rebuild paragraphs from line lengths.
- HTML needs boilerplate removed first (39% of the spec sheet's characters were markup, navigation, footer, and headings moved to metadata); Markdown needs a token parser with tables enabled.
- Every loader returns the same `Document` with source, type, title, page, and section, which chunking and citations depend on.
- A page with no text layer is silently empty: detect it (fewer than 20 characters) and OCR it.

## Go Deeper

- 🛠 **pypdf documentation**, pypdf maintainers (Beginner). Text extraction options, including layout mode, and the known limits of extracting text from PDFs. [pypdf.readthedocs.io](https://pypdf.readthedocs.io/en/stable/)
- 🛠 **Beautiful Soup documentation**, Leonard Richardson (Beginner). Searching the parse tree, `get_text()`, and `decompose()`, all used in `load_html()`. [crummy.com](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)
- 🛠 **markdown-it-py documentation**, Executable Books (Intermediate). The token stream, enabling plugins such as tables, and how inline children work. [markdown-it-py.readthedocs.io](https://markdown-it-py.readthedocs.io/)
- 📘 **PDF 32000-1:2008, Document management — Portable document format**, ISO / Adobe (Advanced). The specification of objects, content streams, and text operators, for when a file extracts strangely. (link unverified)

## Next

[06.04 — Re-ranking with a Cross-Encoder](../04-reranking/README.md)
