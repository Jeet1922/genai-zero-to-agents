import re
from types import ModuleType

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore

from common.docs import load_documents, load_golden_qa
from common.llm import FakeEmbedder, FakeLLM, Message

UNANSWERABLE = {qa.question for qa in load_golden_qa() if qa.type == "unanswerable"}
REFUSAL = "I don't know based on the documents."
QUOTE = "A return shipping fee of $7.50 is deducted from the refund when a customer uses our prepaid label."


def answerer(messages: list[Message]) -> str:
    user = messages[-1].content
    if any(question in user for question in UNANSWERABLE):
        return REFUSAL
    return "According to [1], " + user.split("[1]", 1)[1][:120]


def test_main_runs_offline(lesson, capsys, fake_embedder):
    llm = FakeLLM(responder=answerer)
    lesson("main.py").main(provider=llm, embedder=fake_embedder, limit=5)
    out = capsys.readouterr().out
    # 5 questions x 2 pipelines, both through the same FakeLLM (never ChatOllama in tests).
    assert len(llm.calls) == 10
    assert all(call["temperature"] == 0.0 for call in llm.calls)
    # The tap printed the exact prompt once, with numbered sources and the question.
    assert out.count("exact prompt sent to the model") == 1
    assert re.search(r"\| Human: Sources:", out)
    assert re.search(r"refusal accuracy \(n=1\)\s+1/1\s+1/1", out)
    assert re.search(r"lines of pipeline code\s+\d+\s+\d+", out)
    assert "Hid from you" in out


def test_both_pipelines_send_the_same_prompt_shape(lesson, fake_embedder):
    m = lesson("main.py")
    docs = load_documents()
    llm = FakeLLM(["hand", "chain"])
    hand = m.HandBuiltRAG(llm, fake_embedder, docs)
    answer, hand_docs = hand.answer(QUOTE)
    chain, retriever, n_chunks = m.build_langchain_rag(
        docs, fake_embedder, m.provider_as_runnable(llm), RunnableLambda(lambda pv: pv)
    )
    assert chain.invoke(QUOTE) == "chain"
    assert answer == "hand" and "returns-policy.md" in hand_docs
    assert "returns-policy.md" in [d.metadata["source"] for d in retriever.invoke(QUOTE)]
    assert n_chunks > len(docs)
    for call in llm.calls:
        messages = call["messages"]
        assert [msg.role for msg in messages] == ["system", "user"]
        assert messages[0].content == m.SYSTEM_PROMPT
        assert messages[1].content.startswith("Sources:\n[1] (")
        assert messages[1].content.endswith(f"Question: {QUOTE}")


def test_chunk_text_respects_size_and_overlap(lesson):
    m = lesson("main.py")
    text = " ".join(f"word{i}" for i in range(400))
    chunks = m.chunk_text(text, size=200, overlap=50)
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[0].startswith("word0 ") and chunks[-1].endswith("word399")
    assert chunks[1].split()[0] in chunks[0]  # the next chunk starts inside the previous one
    assert m.chunk_text("short text") == ["short text"]


def test_count_pipeline_lines(lesson, tmp_path):
    m = lesson("main.py")
    source = tmp_path / "sample.py"
    source.write_text(
        "x = 0\n# --- hand-built pipeline ---\n# comment\n\ndef f():\n    return 1\n"
        "# --- end ---\ny = 2\n",
        encoding="utf-8",
    )
    assert m.count_pipeline_lines("# --- hand-built pipeline ---", source) == 2
    assert m.count_pipeline_lines("# --- hand-built pipeline ---") > 10
    assert m.count_pipeline_lines("# --- langchain pipeline ---") > 10


def test_provider_as_runnable_maps_roles(lesson):
    m = lesson("main.py")
    llm = FakeLLM(["ok"])
    prompt = ChatPromptTemplate.from_messages([("system", "Be brief."), ("human", "Hi {name}")])
    assert (prompt | m.provider_as_runnable(llm)).invoke({"name": "Ana"}) == "ok"
    sent = llm.calls[0]["messages"]
    assert [(msg.role, msg.content) for msg in sent] == [
        ("system", "Be brief."),
        ("user", "Hi Ana"),
    ]


def test_format_docs(exercises: ModuleType):
    docs = [
        Document(
            page_content=" Unused items can be returned within 60 days.\n",
            metadata={"source": "returns-policy.md"},
        ),
        Document(page_content="Gift cards never expire.", metadata={"source": "faq.html"}),
        Document(page_content="No source here."),
    ]
    assert exercises.format_docs(docs) == (
        "[1] (returns-policy.md) Unused items can be returned within 60 days.\n\n"
        "[2] (faq.html) Gift cards never expire.\n\n"
        "[3] (unknown) No source here."
    )
    assert exercises.format_docs([]) == ""


class CountingEmbedder:
    def __init__(self, inner: FakeEmbedder) -> None:
        self.inner, self.name, self.dimension, self.calls = inner, "counting", inner.dimension, 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return self.inner.embed(texts)


def test_embeddings_adapter(exercises: ModuleType, fake_embedder):
    counting = CountingEmbedder(fake_embedder)
    adapter = exercises.EmbeddingsAdapter(counting)
    assert isinstance(adapter, Embeddings)
    texts = ["tent pole repair", "gift card balance"]
    assert adapter.embed_documents(texts) == fake_embedder.embed(texts)
    assert counting.calls == 1  # one batched call, not one per text
    assert adapter.embed_query("tent") == fake_embedder.embed(["tent"])[0]
    assert adapter.embed_documents([]) == [] and counting.calls == 2
    store = InMemoryVectorStore(embedding=adapter)
    store.add_documents(
        [
            Document(page_content="Tent poles are covered for 5 years.", metadata={"source": "t"}),
            Document(page_content="Gift cards never expire.", metadata={"source": "g"}),
        ]
    )
    assert store.similarity_search("gift cards expire", k=1)[0].metadata["source"] == "g"


def test_build_chain(exercises: ModuleType):
    doc = Document(
        page_content="Refunds take 5 business days.", metadata={"source": "returns-policy.md"}
    )
    retriever = RunnableLambda(lambda question: [doc])
    echo = RunnableLambda(lambda prompt_value: prompt_value.to_string())
    answer = exercises.build_chain(retriever, echo).invoke("How long do refunds take?")
    assert isinstance(answer, str)
    assert "[1] (returns-policy.md) Refunds take 5 business days." in answer
    assert answer.rstrip().endswith("Question: How long do refunds take?")
    assert answer.startswith("System: ")
    # A chat model returns a message object; StrOutputParser must turn it into a string.
    chat_model = RunnableLambda(lambda prompt_value: AIMessage(content="5 business days [1]."))
    assert exercises.build_chain(retriever, chat_model).invoke("refunds?") == "5 business days [1]."
