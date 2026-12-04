import math
import re
from types import ModuleType

import pytest

from common.docs import load_documents, split_passages

UNREACHABLE_DSN = "postgresql://genai:genai@127.0.0.1:1/genai"  # port 1: refused at once


def test_main_runs_offline(lesson, capsys, fake_embedder, tmp_path, monkeypatch):
    monkeypatch.setenv("GENAI_PGVECTOR_DSN", UNREACHABLE_DSN)
    lesson("main.py").main(embedder=fake_embedder, chroma_dir=tmp_path / "chroma")
    out = capsys.readouterr().out
    assert "records after reopen" in out
    assert re.search(r"update survived\s+True", out)
    assert re.search(r"delete survived\s+True", out)
    assert "skipped: start it with docker compose" in out
    assert "genai:***@" in out and "genai:genai@" not in out  # password masked
    assert "pgvector" in out.split("[Step 13]")[1]  # the trade-off table still prints


def test_chroma_round_trip(lesson, fake_embedder, tmp_path):
    m = lesson("main.py")
    passages = split_passages(load_documents())[:40]
    vectors = fake_embedder.embed([m.embedding_text(p) for p in passages])
    client = m.open_chroma(tmp_path / "db")
    collection = m.create_collection(client, "round_trip")
    m.add_passages(collection, passages, vectors)
    assert collection.count() == len(passages)

    # A passage's own vector is its nearest neighbor, with cosine similarity ~1.
    hits = m.chroma_query(collection, vectors[5], n_results=3)
    assert hits[0].id == passages[5].id
    assert hits[0].similarity == pytest.approx(1.0, abs=1e-4)

    # The metadata filter is applied: every hit comes from the requested document.
    doc = passages[0].doc
    filtered = m.chroma_query(collection, vectors[-1], n_results=3, where={"doc": doc})
    assert filtered and all(h.doc == doc for h in filtered)


def test_helpers(lesson):
    m = lesson("main.py")
    assert m.doc_type("faq.html") == "html"
    assert m.doc_type("returns-policy.md") == "md"
    assert (
        m.mask_dsn("postgresql://genai:s3cret@db:5432/genai")
        == "postgresql://genai:***@db:5432/genai"
    )


@pytest.mark.docker
def test_pgvector_end_to_end(lesson, capsys, fake_embedder, tmp_path):
    # Needs: docker compose -f modules/05-embeddings-vector-search/04-vector-databases/docker-compose.yml up -d
    lesson("main.py").main(embedder=fake_embedder, chroma_dir=tmp_path / "chroma")
    out = capsys.readouterr().out
    assert re.search(r"uses the HNSW index\s+True", out)
    assert "skipped" not in out


def test_to_pgvector_literal(exercises: ModuleType):
    assert exercises.to_pgvector_literal([0.1, 0.2]) == "[0.1,0.2]"
    assert exercises.to_pgvector_literal([1, -2.5, 0]) == "[1.0,-2.5,0.0]"
    for bad in ([], [math.nan], [1.0, math.inf]):
        with pytest.raises(ValueError):
            exercises.to_pgvector_literal(bad)


def test_build_where(exercises: ModuleType):
    assert exercises.build_where({}) is None
    assert exercises.build_where({"doc": "faq.html"}) == {"doc": "faq.html"}
    assert exercises.build_where({"doc": ["a.md", "b.md"]}) == {"doc": {"$in": ["a.md", "b.md"]}}
    assert exercises.build_where({"doc_type": "md", "doc": ("a.md",)}) == {
        "$and": [{"doc_type": "md"}, {"doc": {"$in": ["a.md"]}}]
    }
    with pytest.raises(ValueError):
        exercises.build_where({"doc": []})


def test_in_memory_vector_store(exercises: ModuleType):
    store = exercises.InMemoryVectorStore()
    store.upsert("returns#1", [1.0, 0.0], {"doc": "returns-policy.md"})
    store.upsert("returns#2", [0.8, 0.6], {"doc": "returns-policy.md"})
    store.upsert("faq#1", [0.9, 0.1], {"doc": "faq.html"})
    store.upsert("tent#1", [0.0, 1.0], {"doc": "care-guide-tent.md"})
    assert len(store) == 4

    top = store.query([1.0, 0.0], k=2)
    assert [i for i, _ in top] == ["returns#1", "faq#1"]
    assert top[0][1] == pytest.approx(1.0)

    # Filter BEFORE ranking: k results even though the best global matches are excluded.
    filtered = store.query([1.0, 0.0], k=2, where={"doc": "care-guide-tent.md"})
    assert filtered == [("tent#1", pytest.approx(0.0))]
    assert [i for i, _ in store.query([1.0, 0.0], k=5, where={"doc": "returns-policy.md"})] == [
        "returns#1",
        "returns#2",
    ]

    # Upsert replaces; ties are broken by id; delete reports whether something was removed.
    store.upsert("faq#1", [1.0, 0.0], {"doc": "faq.html"})
    assert [i for i, _ in store.query([2.0, 0.0], k=2)] == ["faq#1", "returns#1"]
    assert store.delete("faq#1") is True
    assert store.delete("faq#1") is False
    assert len(store) == 3
    assert store.query([0.0, 0.0], k=1)[0][1] == 0.0
    with pytest.raises(ValueError):
        store.upsert("bad", [1.0, 0.0, 0.0])
