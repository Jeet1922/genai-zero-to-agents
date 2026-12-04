"""06.01 exercises: chunking, prompt building, and citation parsing. Run the checks with:

uv run pytest modules/06-rag/01-rag-from-scratch --target=exercises
"""

from collections.abc import Sequence

from common.docs import Passage
from common.llm import Message

I_DONT_KNOW = "I don't know based on the documents."


# Exercise 1 (easy)
def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text on whitespace into chunks of `size` words, joined with single spaces.

    Each chunk starts `size - overlap` words after the previous one, so neighbours share
    `overlap` words. Stop after the chunk that contains the last word (no extra chunk made only
    of repeated words). Empty or whitespace-only text returns [].
    Raise ValueError unless size > 0 and 0 <= overlap < size.
    Example: chunk_words("a b c d e", size=3, overlap=1) -> ["a b c", "c d e"].
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def build_prompt(question: str, passages: Sequence[Passage]) -> list[Message]:
    """Return [system message, user message] for a grounded, cited answer.

    System message: tell the model to answer only from the sources, to cite like [2], and to
    say exactly I_DONT_KNOW when the sources don't contain the answer (include that sentence).
    User message:
      - starts with "Sources:"
      - for each passage, numbered from 1, a header line "[i] <doc>" (you may append
        " > <section>" when the section is not empty) followed on the next line by its text
      - if there are no passages, the line "(no sources found)" instead
      - ends with the line "Question: <question>"
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def extract_citations(answer: str, n_sources: int) -> list[int]:
    """Sorted, unique source numbers cited in an answer.

    Recognize [2], adjacent markers like [1][3], lists like [2, 4] or [2,4], and spaces inside
    the brackets like [ 3 ]. Ignore numbers outside 1..n_sources (the model invented a source)
    and bracketed text that is not a citation, such as [note] or [2a].
    Example: extract_citations("Yes [2][1]. Also [2, 7].", 4) -> [1, 2].
    """
    raise NotImplementedError("TODO: exercise 3")
