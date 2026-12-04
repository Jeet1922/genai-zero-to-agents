"""06.08 reference solutions."""

from common import exit_missing
from common.llm import EmbeddingProvider

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import Runnable, RunnablePassthrough
except ImportError as exc:
    exit_missing(exc, "rag")

SYSTEM_PROMPT = (
    "Answer the question using ONLY the numbered sources. Cite sources like [1]. If the "
    'sources do not contain the answer, reply with exactly: "I don\'t know based on the documents."'
)
USER_TEMPLATE = "Sources:\n{context}\n\nQuestion: {question}"


# Exercise 1 (easy)
def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] ({d.metadata.get('source', 'unknown')}) {d.page_content.strip()}"
        for i, d in enumerate(docs, start=1)
    )


# Exercise 2 (medium)
class EmbeddingsAdapter(Embeddings):
    def __init__(self, inner: EmbeddingProvider) -> None:
        self.inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed(list(texts)) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed([text])[0]


# Exercise 3 (hard)
def build_chain(retriever: Runnable, llm_runnable: Runnable) -> Runnable:
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", USER_TEMPLATE)])
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm_runnable
        | StrOutputParser()
    )
