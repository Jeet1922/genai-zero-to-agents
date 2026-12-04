"""06.08 exercises: the LangChain pieces of a RAG pipeline. Run the checks with:

uv run pytest modules/06-rag/08-rag-with-a-framework --target=exercises
"""

from common import exit_missing
from common.llm import EmbeddingProvider

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.runnables import Runnable
except ImportError as exc:
    exit_missing(exc, "rag")

SYSTEM_PROMPT = (
    "Answer the question using ONLY the numbered sources. Cite sources like [1]. If the "
    'sources do not contain the answer, reply with exactly: "I don\'t know based on the documents."'
)
USER_TEMPLATE = "Sources:\n{context}\n\nQuestion: {question}"


# Exercise 1 (easy)
def format_docs(docs: list[Document]) -> str:
    """Number the documents for the prompt, one block per document, blocks separated by a
    blank line:

        [1] (returns-policy.md) Unused items can be returned within 60 days.

        [2] (faq.html) Gift cards never expire.

    The source comes from doc.metadata["source"] ("unknown" if missing); the text is
    doc.page_content with leading and trailing whitespace removed. No documents -> "".
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
class EmbeddingsAdapter(Embeddings):
    """Make any course EmbeddingProvider usable wherever LangChain expects Embeddings.

    - __init__(inner): keep the wrapped provider.
    - embed_documents(texts): one vector per text, in order, using a single inner.embed()
      call; an empty list returns [] without calling the model.
    - embed_query(text): the vector for one text.
    """

    def __init__(self, inner: EmbeddingProvider) -> None:
        raise NotImplementedError("TODO: exercise 2")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("TODO: exercise 2")

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def build_chain(retriever: Runnable, llm_runnable: Runnable) -> Runnable:
    """Compose an LCEL chain that maps a question string to an answer string.

    - retriever: a Runnable from question string to list[Document]
    - llm_runnable: a Runnable that takes a prompt value and returns a message or a string

    Build a ChatPromptTemplate from SYSTEM_PROMPT (system) and USER_TEMPLATE (human). Fill
    {context} with format_docs(retrieved documents) and {question} with the question itself
    (RunnablePassthrough), then pipe prompt -> llm_runnable -> StrOutputParser() so the chain
    always returns a plain string.
    """
    raise NotImplementedError("TODO: exercise 3")
