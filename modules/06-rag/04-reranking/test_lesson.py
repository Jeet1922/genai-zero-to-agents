import re
from types import ModuleType

import pytest

from common.docs import Passage
from common.retrieval import Hit


class FakeCrossEncoder:
    """Stands in for CrossEncoder: scores a pair by how many query words the passage contains."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def predict(self, pairs: list[tuple[str, str]], /) -> list[float]:
        self.batches.append(len(pairs))
        scores = []
        for query, passage in pairs:
            words = set(re.findall(r"[a-z0-9]+", passage.lower()))
            scores.append(float(sum(w in words for w in re.findall(r"[a-z0-9]+", query.lower()))))
        return scores


def hit(pid: str, doc: str, text: str, score: float) -> Hit:
    return Hit(Passage(doc, "", text, pid), score)


def test_main_runs_offline(lesson, capsys, fake_embedder):
    fake_ce = FakeCrossEncoder()
    lesson("main.py").main(embedder=fake_embedder, cross_encoder=fake_ce)
    out = capsys.readouterr().out
    for label in ["dense only (stage 1)", "dense + word overlap", "dense + cross-encoder"]:
        assert label in out
    assert "ceiling (recall@20)" in out
    assert "stage 2: cross-encoder" in out
    assert "moved up" in out
    # warm-up (1 pair), the walk-through question, then one batch of 20 per answerable question.
    assert fake_ce.batches[0] == 1
    assert set(fake_ce.batches[1:]) == {20}
    assert len(fake_ce.batches) == 1 + 1 + 36


def test_overlap_reranker_and_rerank(lesson):
    m = lesson("main.py")
    assert m.content_words("Can I get the difference back?") == {"difference", "back"}
    assert m.overlap_fraction("refund the difference", "We refund the price difference.") == 1.0
    assert m.overlap_fraction("the", "anything") == 0.0  # only stopwords: no bonus
    hits = [
        hit("a", "faq.html", "Store hours", 0.50),
        hit("b", "price-adjustment-policy.md", "We refund the difference", 0.45),
    ]
    scores = m.overlap_scores("refund difference", hits)
    assert scores == pytest.approx([0.50, 0.55])
    assert [h.passage.id for h in m.rerank(hits, scores)] == ["b", "a"]
    with pytest.raises(ValueError):
        m.rerank(hits, [1.0])


def test_cross_encoder_scorer_batches_pairs(lesson):
    m = lesson("main.py")
    fake_ce = FakeCrossEncoder()
    hits = [hit("a", "d", "tent poles", 0.9), hit("b", "d", "warranty covers tent poles", 0.8)]
    scores = m.cross_encoder_scorer(fake_ce)("warranty tent", hits)
    assert scores == [1.0, 2.0]
    assert fake_ce.batches == [2]  # one call for all candidates


def test_evaluate(lesson):
    m = lesson("main.py")
    assert m.first_relevant_rank(["faq.html", "returns-policy.md"], ["returns-policy.md"]) == 2
    result = m.evaluate([1, 3, None, 2])
    assert result.recall_at_1 == 0.25
    assert result.recall_at_3 == 0.75
    assert result.mrr == pytest.approx((1 + 1 / 3 + 1 / 2) / 4)


def test_rerank_exercise(exercises: ModuleType):
    assert exercises.rerank(["a", "b", "c"], [0.1, 0.9, 0.1]) == ["b", "a", "c"]
    assert exercises.rerank(["x", "y", "z"], [1.0, 1.0, 1.0]) == ["x", "y", "z"]  # stable
    assert exercises.rerank(["a", "b"], [-2.0, -1.0]) == ["b", "a"]
    assert exercises.rerank([], []) == []
    with pytest.raises(ValueError):
        exercises.rerank(["a"], [1.0, 2.0])


def test_rank_of_first_relevant(exercises: ModuleType):
    docs = ["faq.html", "returns-policy.md", "returns-policy.md"]
    assert exercises.rank_of_first_relevant(docs, {"returns-policy.md"}) == 2
    assert exercises.rank_of_first_relevant(docs, ["faq.html", "returns-policy.md"]) == 1
    assert exercises.rank_of_first_relevant(docs, {"gift-cards.md"}) is None
    assert exercises.rank_of_first_relevant([], {"faq.html"}) is None
    assert exercises.rank_of_first_relevant(docs, set()) is None


def test_two_stage(exercises: ModuleType):
    corpus = ["p1", "p2", "p3", "p4", "p5"]
    retrieve_calls: list[int] = []
    score_calls: list[list[str]] = []

    def retrieve(query: str, k: int) -> list[str]:
        retrieve_calls.append(k)
        return corpus[:k]

    def score(query: str, candidates: list[str]) -> list[float]:
        score_calls.append(candidates)
        return [{"p3": 0.9, "p1": 0.5}.get(c, 0.1) for c in candidates]

    assert exercises.two_stage("q", retrieve, score, k_retrieve=4, k_final=3) == ["p3", "p1", "p2"]
    assert retrieve_calls == [4]
    assert score_calls == [["p1", "p2", "p3", "p4"]]  # one call, every candidate

    score_calls.clear()
    assert exercises.two_stage("q", lambda q, k: [], score, 5, 2) == []
    assert score_calls == []  # nothing to score, no expensive call
    with pytest.raises(ValueError):
        exercises.two_stage("q", retrieve, score, k_retrieve=2, k_final=3)
    with pytest.raises(ValueError):
        exercises.two_stage("q", retrieve, lambda q, c: [1.0], 3, 2)
