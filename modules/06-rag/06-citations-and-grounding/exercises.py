"""06.06 exercises: checking a cited answer with plain code. Run the checks with:

uv run pytest modules/06-rag/06-citations-and-grounding --target=exercises
"""

from collections.abc import Sequence


# Exercise 1 (easy)
def split_answer_sentences(text: str) -> list[str]:
    """Split an answer into sentences, stripped of surrounding whitespace, empty ones dropped.

    - A sentence ends at ".", "!" or "?" followed by whitespace or the end of the text.
    - Citation markers right after the punctuation stay with that sentence:
      "Returns take 60 days. [1] Pro members get 90. [2]"
          -> ["Returns take 60 days. [1]", "Pro members get 90. [2]"]
    - A line break always ends a sentence, and a leading bullet ("- ", "* ", "1. ") is removed.
    - "$7.50" does not end a sentence (no whitespace after the period), and neither do the
      abbreviations "e.g.", "i.e.", "vs.", "U.S." (any case).
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def citation_report(answer: str, n_sources: int) -> dict[str, object]:
    """Check the citations of an answer that was given sources [1]..[n_sources].

    Citations look like [2], [2][3], or [2, 3]. Split the answer with split_answer_sentences.
    Return a dict with:
      "coverage": share of sentences with at least one VALID citation (0.0 for an empty answer)
      "invalid": sorted list of distinct cited numbers outside 1..n_sources
      "uncited_sentences": the sentences without a valid citation, in order
    A sentence whose only citation is invalid counts as uncited.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def verify_quotes(quotes: Sequence[str], sources: Sequence[str]) -> list[bool]:
    """For each quote, True if it appears verbatim inside at least one source.

    Before comparing, normalize both sides:
      - curly quote marks become straight ones (“ ” -> ", ‘ ’ -> ')
      - every run of whitespace (spaces, tabs, newlines) becomes one space
      - case is ignored
    Also strip quote marks and spaces from the two ends of each quote (models often wrap
    quotes in quote marks). An empty quote is never verified. A quote must be found within
    ONE source; it may not be stitched together from two.
    """
    raise NotImplementedError("TODO: exercise 3")
