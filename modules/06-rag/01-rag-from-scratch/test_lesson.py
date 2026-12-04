from types import ModuleType

import pytest

from common.docs import Passage, load_golden_qa
from common.llm import FakeEmbedder, FakeLLM, Message


def rag_responder(messages: list[Message]) -> str:
    """Answer RAG prompts with citations, closed-book prompts without."""
    if "Sources:" in messages[-1].content:
        if "discount to college students" in messages[-1].content:
            return "I don't know based on the documents."
        return "Unused items can be returned within 60 days [1][2], or 90 for Pro [2, 9]."
    return "Usually 30 days."


def test_word_windows_cover_every_word(lesson):
    m = lesson("main.py")
    assert m.word_windows(10, 4, 1) == [(0, 4), (3, 7), (6, 10)]
    assert m.word_windows(3, 4, 1) == [(0, 3)]
    assert m.chunk_words("a b c d e f", 4, 2) == ["a b c d", "c d e f"]
    with pytest.raises(ValueError):
        m.word_windows(10, 4, 4)


def test_chunk_document_tracks_sections(lesson):
    m = lesson("main.py")
    text = (
        "# Warranty Policy\n\nIntro words here for the whole policy.\n\n## Coverage\n\n"
        + "covered " * 30
    )
    chunks = m.chunk_document("warranty-policy.md", text, size=10, overlap=2)
    assert chunks[0].section == "Warranty Policy"
    assert chunks[-1].section == "Coverage"
    assert chunks[0].id == "warranty-policy.md#0"
    assert all("#" not in c.text.split() for c in chunks)


def test_store_search_ranks_matching_chunk_first(lesson):
    m = lesson("main.py")
    chunks = [
        Passage("returns-policy.md", "Returns", "return unused items within 60 days", "r#0"),
        Passage("gift-cards.md", "Expiry", "gift cards never expire", "g#0"),
    ]
    store = m.InMemoryVectorStore(FakeEmbedder(), chunks)
    hits = store.search("do gift cards expire", k=2)
    assert hits[0][0].doc == "gift-cards.md"
    assert hits[0][1] >= hits[1][1]


def test_main_runs_offline(lesson, capsys, fake_embedder):
    llm = FakeLLM(responder=rag_responder)
    lesson("main.py").main(provider=llm, embedder=fake_embedder)
    out = capsys.readouterr().out
    assert "06.01" in out and "right doc retrieved" in out and "Closed book" in out
    assert "cited [1]" in out and "tokens" in out
    # 5 RAG answers + 2 closed-book answers, all at temperature 0
    assert len(llm.calls) == 7
    assert all(call["temperature"] == 0 for call in llm.calls)
    rag_prompt = llm.calls[0]["messages"][-1].content
    assert "[1] " in rag_prompt and "[4] " in rag_prompt and "[5] " not in rag_prompt
    assert "I don't know based on the documents." in llm.calls[0]["messages"][0].content


def test_main_accepts_custom_questions(lesson, capsys, fake_embedder):
    golden = {qa.id: qa for qa in load_golden_qa()}
    llm = FakeLLM(responder=rag_responder)
    lesson("main.py").main(provider=llm, embedder=fake_embedder, questions=[golden["q07"]])
    assert len(llm.calls) == 2  # one RAG answer, one closed-book answer
    assert "q07" in capsys.readouterr().out


def test_chunk_words(exercises: ModuleType):
    assert exercises.chunk_words("a b c d e", 3, 1) == ["a b c", "c d e"]
    assert exercises.chunk_words("a b c d e f g", 3, 0) == ["a b c", "d e f", "g"]
    assert exercises.chunk_words("one  two\nthree", 10, 2) == ["one two three"]
    assert exercises.chunk_words("   ", 5, 1) == []
    words = " ".join(f"w{i}" for i in range(250))
    chunks = exercises.chunk_words(words, 120, 20)
    assert [len(c.split()) for c in chunks] == [120, 120, 50]
    assert chunks[1].split()[0] == "w100"
    for size, overlap in [(0, 0), (5, 5), (5, -1)]:
        with pytest.raises(ValueError):
            exercises.chunk_words(words, size, overlap)


def test_build_prompt(exercises: ModuleType):
    passages = [
        Passage("returns-policy.md", "Return window", "Unused items: 60 days.", "r#0"),
        Passage("loyalty-program-terms.md", "", "Pro members get 90-day returns.", "l#3"),
    ]
    messages = exercises.build_prompt("How long do I have to return a jacket?", passages)
    assert [m.role for m in messages] == ["system", "user"]
    assert "I don't know based on the documents." in messages[0].content
    assert "[2]" in messages[0].content or "cite" in messages[0].content.lower()
    lines = messages[1].content.splitlines()
    assert lines[0].startswith("Sources:")
    first = next(i for i, line in enumerate(lines) if line.startswith("[1] returns-policy.md"))
    assert lines[first + 1] == "Unused items: 60 days."
    second = next(i for i, line in enumerate(lines) if line.startswith("[2] "))
    assert "loyalty-program-terms.md" in lines[second]
    assert lines[second + 1] == "Pro members get 90-day returns."
    assert lines[-1] == "Question: How long do I have to return a jacket?"

    empty = exercises.build_prompt("Do you price match?", [])
    assert "(no sources found)" in empty[1].content
    assert "[1]" not in empty[1].content


def test_extract_citations(exercises: ModuleType):
    f = exercises.extract_citations
    assert f("Returns take 60 days [2].", 4) == [2]
    assert f("Yes [2][1]. Also [2, 7].", 4) == [1, 2]
    assert f("See [3,4] and [ 1 ].", 4) == [1, 3, 4]
    assert f("No citations here.", 4) == []
    assert f("[0] and [5] are invented; [note] and [2a] are not citations.", 4) == []
    assert f("I don't know based on the documents.", 4) == []
