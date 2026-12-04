"""06.03 exercises: cleaning extracted PDF text and splitting Markdown into sections. Run the checks with:

uv run pytest modules/06-rag/03-document-loading --target=exercises
"""

from collections.abc import Sequence


# Exercise 1 (easy)
def strip_repeated_lines(pages: Sequence[str], min_fraction: float = 0.5) -> list[str]:
    """Remove header and footer lines that repeat across the pages of one PDF.

    - Compare lines after stripping surrounding whitespace and replacing every run of digits
      with "#", so "Page 1 of 3" and "Page 2 of 3" count as the same line.
    - A line is boilerplate when its normalized form appears on more than min_fraction of the
      pages (count each page at most once). Blank lines are never boilerplate.
    - Return one string per page: the remaining lines, stripped, joined with "\\n", with blank
      lines dropped.
    - With fewer than 2 pages there is nothing to compare: return the pages unchanged.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def dehyphenate(text: str) -> str:
    """Rejoin words that were hyphenated at a line end: "exam-\\nple" -> "example".

    Rule: join only when the line ends with "-" preceded by a lowercase letter AND the next
    line starts with a lowercase letter. Remove the hyphen and the line break (and any spaces
    or tabs around the line break). Everything else stays as it is, so "HP-TENT-\\n2P" and
    "Warranty-\\nDesk" keep their hyphen and line break. A real compound split at a line end,
    like "well-\\nknown", becomes "wellknown": the rule cannot tell, which is why it is a rule
    of thumb.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def markdown_sections(text: str) -> list[tuple[tuple[str, ...], str]]:
    """Split Markdown into (heading path, body) pairs.

    - A heading is a line that starts with 1 to 6 "#" followed by a space ("#hashtag" is not).
      Strip trailing "#" characters and spaces from the heading text.
    - The heading path lists the open headings from the outermost level down, e.g.
      ("Warranty Policy", "Coverage periods", "Tents"). A heading closes every open heading of
      the same or a deeper level; skipped levels are fine ("#" then "###").
    - The body is the lines between a heading and the next heading, joined with "\\n" and
      stripped of surrounding whitespace. Text before the first heading has path ().
    - Lines inside fenced code blocks (between lines starting with ```) are body text, even
      if they start with "#".
    - Leave out sections whose body is empty.
    """
    raise NotImplementedError("TODO: exercise 3")
