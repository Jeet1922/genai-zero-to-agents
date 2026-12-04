"""06.02 exercises: sentence splitting, greedy packing, and heading-aware chunks. Run the checks with:

uv run pytest modules/06-rag/02-chunking-strategies --target=exercises
"""

from collections.abc import Sequence


# Exercise 1 (easy)
def split_sentences(text: str) -> list[str]:
    """Split text into sentences with a regular expression.

    - Each line is handled separately: a line break always ends a sentence.
    - Inside a line, a sentence ends at '.', '!' or '?' (optionally followed by a closing
      quote or parenthesis) when whitespace follows and the next character is an uppercase
      letter, a digit, or an opening quote.
    - So "$0.70 per mile" and "e.g. a towel" are not split.
    - Strip each sentence and drop empty ones.
    Example: split_sentences("Returns are free. Exchanges too!\\nShips in 2 days.")
             -> ["Returns are free.", "Exchanges too!", "Ships in 2 days."]
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def pack(units: Sequence[str], max_words: int) -> list[str]:
    """Greedily pack units (sentences or paragraphs) into chunks of at most max_words words.

    - Keep units in order; join the units of one chunk with a single space.
    - Start a new chunk when adding the next unit would exceed max_words.
    - Never split a unit, unless that unit alone has more than max_words words: then close the
      current chunk and emit the long unit as consecutive max_words-word pieces.
    - Skip empty or whitespace-only units. Raise ValueError if max_words <= 0.
    Example: pack(["a b", "c d e", "f"], 4) -> ["a b", "c d e f"]
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def heading_aware_chunks(markdown_text: str, doc_title: str, max_words: int) -> list[str]:
    """Chunk Markdown without crossing section boundaries, with a breadcrumb prefix.

    - Lines starting with 1 to 6 '#' followed by a space are headings. The level-1 heading is
      the document title: skip it (doc_title is given).
    - The breadcrumb of a section is doc_title followed by the path of enclosing headings of
      level 2 and deeper, joined with " > ". A heading closes every open heading of the same
      or a deeper level. Text before the first level-2+ heading has breadcrumb doc_title.
    - A paragraph is a run of non-blank lines, joined with single spaces.
    - Pack the paragraphs of each section with pack(paragraphs, max_words) (exercise 2);
      the breadcrumb does not count toward max_words.
    - Each chunk is f"{breadcrumb}: {packed text}". Sections with no text produce no chunks.
    Example: "# Gift Cards\\n\\n## Expiry\\n\\nNever expire." with doc_title "Gift Cards"
             -> ["Gift Cards > Expiry: Never expire."]
    """
    raise NotImplementedError("TODO: exercise 3")
