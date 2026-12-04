"""Reference solutions for 06.01."""

import re
from collections.abc import Sequence

from common.docs import Passage
from common.llm import Message

I_DONT_KNOW = "I don't know based on the documents."
CITATION = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def build_prompt(question: str, passages: Sequence[Passage]) -> list[Message]:
    system = (
        "You are a support assistant for Harbor & Pine Outfitters. "
        "Answer only from the numbered sources, not from your own knowledge. "
        "Cite every fact with its source number in square brackets, like [2]. "
        f"If the sources don't contain the answer, say '{I_DONT_KNOW}'"
    )
    blocks = []
    for i, passage in enumerate(passages, start=1):
        header = f"[{i}] {passage.doc}"
        if passage.section:
            header += f" > {passage.section}"
        blocks.append(f"{header}\n{passage.text}")
    sources = "\n\n".join(blocks) if blocks else "(no sources found)"
    user = f"Sources:\n\n{sources}\n\nQuestion: {question}"
    return [Message.system(system), Message.user(user)]


def extract_citations(answer: str, n_sources: int) -> list[int]:
    cited = set()
    for group in CITATION.findall(answer):
        for number in group.split(","):
            value = int(number)
            if 1 <= value <= n_sources:
                cited.add(value)
    return sorted(cited)
