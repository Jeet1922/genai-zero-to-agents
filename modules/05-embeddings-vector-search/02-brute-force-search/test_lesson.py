from types import ModuleType

import numpy as np
import pytest


def test_search_returns_best_first(lesson):
    m = lesson("main.py")
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    idx, scores = m.search(matrix, np.array([1.0, 0.0], dtype=np.float32), k=2)
    assert idx.tolist() == [0, 2]
    np.testing.assert_allclose(scores, [1.0, 0.6], atol=1e-6)
    idx_all, _ = m.search(matrix, np.array([0.0, 1.0], dtype=np.float32), k=10)
    assert idx_all.tolist() == [1, 2, 0]


def test_lesson_metrics(lesson):
    m = lesson("main.py")
    ranked = [["returns-policy.md", "faq.html"], ["faq.html", "gift-cards.md"], ["faq.html"]]
    relevant = [{"returns-policy.md"}, {"gift-cards.md"}, {"privacy-policy.md"}]
    assert m.recall_at_k(ranked, relevant, 1) == pytest.approx(1 / 3)
    assert m.recall_at_k(ranked, relevant, 2) == pytest.approx(2 / 3)
    assert m.mrr(ranked, relevant) == pytest.approx((1 + 0.5 + 0) / 3)


def test_main_runs_with_fake_embedder(lesson, capsys, fake_embedder):
    lesson("main.py").main(embedder=fake_embedder)  # offline: no model download
    out = capsys.readouterr().out
    assert "recall@1" in out and "MRR" in out and "mean top-1" in out


def test_top_k_indices(exercises: ModuleType):
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    assert exercises.top_k_indices(scores, 2).tolist() == [1, 3]
    assert exercises.top_k_indices(scores, 10).tolist() == [1, 3, 2, 0]
    assert len(exercises.top_k_indices(scores, 0)) == 0
    rng = np.random.default_rng(1)
    big = rng.random(1000)
    assert exercises.top_k_indices(big, 5).tolist() == np.argsort(-big)[:5].tolist()


def test_recall_and_reciprocal_rank(exercises: ModuleType):
    ranked = ["returns-policy.md", "returns-policy.md", "faq.html", "warranty-policy.md"]
    relevant = {"returns-policy.md", "warranty-policy.md"}
    assert exercises.recall_at_k(ranked, relevant, 2) == pytest.approx(0.5)
    assert exercises.recall_at_k(ranked, relevant, 4) == pytest.approx(1.0)
    assert exercises.reciprocal_rank(ranked, {"faq.html"}) == pytest.approx(1 / 3)
    assert exercises.reciprocal_rank(ranked, {"gift-cards.md"}) == 0.0
    with pytest.raises(ValueError):
        exercises.recall_at_k(ranked, set(), 3)


def test_vector_index(exercises: ModuleType):
    index = exercises.VectorIndex()
    assert index.search(np.array([1.0, 0.0]), k=3) == []
    index.add(["refunds", "shipping", "warranty"], np.array([[2.0, 0.0], [0.0, 5.0], [1.0, 1.0]]))
    assert len(index) == 3
    results = index.search(np.array([3.0, 0.0]), k=2)
    assert [i for i, _ in results] == ["refunds", "warranty"]
    assert results[0][1] == pytest.approx(1.0) and results[1][1] == pytest.approx(2**-0.5)
    assert isinstance(results[0][1], float)

    index.remove("refunds")
    assert len(index) == 2
    assert [i for i, _ in index.search(np.array([1.0, 0.0]), k=5)] == ["warranty", "shipping"]
    with pytest.raises(KeyError):
        index.remove("refunds")

    index.add(["refunds"], np.array([[1.0, 0.0]]))
    assert index.search(np.array([1.0, 0.0]), k=1)[0][0] == "refunds"
    with pytest.raises(ValueError):
        index.add(["shipping"], np.array([[1.0, 2.0]]))  # duplicate id
    with pytest.raises(ValueError):
        index.add(["gift-cards"], np.array([[1.0, 2.0, 3.0]]))  # wrong dimension
    with pytest.raises(ValueError):
        index.add(["empty"], np.array([[0.0, 0.0]]))  # cannot normalize
