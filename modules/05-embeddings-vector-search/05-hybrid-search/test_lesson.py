import math
from types import ModuleType

import numpy as np
import pytest

from common.docs import QA

# Small corpus with hand-computed BM25 scores for the query ["refund"] (k1=1.5, b=0.75):
# N=3, df=2 -> idf = ln(1.5/2.5 + 1) = ln(1.6); lengths 2, 3, 1 -> avg_len = 2.
DOCS = [["refund", "policy"], ["refund", "refund", "window"], ["tent"]]
IDF = math.log(1.6)
EXPECTED = [IDF * 1.0, IDF * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 1.5)), 0.0]


def test_main_runs_with_fake_embedder(lesson, capsys, fake_embedder):
    lesson("main.py").main(embedder=fake_embedder)  # offline: no model download
    out = capsys.readouterr().out
    assert "average top-5 overlap" in out
    assert "hybrid (RRF)" in out
    assert "exact_term (probe)" in out
    assert "weighted, alpha=0.5" in out


def test_bm25_class_matches_hand_computation(lesson):
    bm25 = lesson("main.py").BM25(DOCS)
    np.testing.assert_allclose(bm25.scores(["refund"]), EXPECTED)
    assert bm25.idf("refund") == pytest.approx(IDF)
    assert bm25.idf("tent") > bm25.idf("refund")  # rarer term, higher weight


def test_rrf_and_fusion_helpers(lesson):
    m = lesson("main.py")
    fused = m.reciprocal_rank_fusion([["a", "b", "c"], ["d", "b", "c"]], k=60)
    assert [i for i, _ in fused][:2] == ["b", "c"]  # in both lists beats top of one list
    np.testing.assert_allclose(m.min_max(np.array([2.0, 4.0, 3.0])), [0.0, 1.0, 0.5])
    blended = m.weighted_fusion(np.array([0.0, 10.0]), np.array([1.0, 0.0]), alpha=0.7)
    np.testing.assert_allclose(blended, [0.7, 0.3])


def test_evaluate(lesson):
    m = lesson("main.py")
    doc_of = {"r#0": "returns-policy.md", "f#0": "faq.html", "t#0": "care-guide-tent.md"}
    qas = [
        QA("q1", "", "", ["returns-policy.md"], "", "lookup"),
        QA("q2", "", "", ["care-guide-tent.md"], "", "lookup"),
    ]
    rankings = {"q1": ["r#0", "f#0", "t#0"], "q2": ["f#0", "r#0", "t#0"]}
    result = m.evaluate(rankings, qas, doc_of)
    assert result.recall_at_1 == 0.5
    assert result.recall_at_5 == 1.0
    assert result.mrr == pytest.approx((1 + 1 / 3) / 2)


def test_tokenize(exercises: ModuleType):
    assert exercises.tokenize("Is the HP-TENT-2P in stock?") == [
        "is",
        "the",
        "hp-tent-2p",
        "in",
        "stock",
    ]
    assert exercises.tokenize("Refund: $7.50, SEV2!") == ["refund", "7", "50", "sev2"]
    assert exercises.tokenize("-ready-") == ["ready"]
    assert exercises.tokenize("") == []


def test_bm25_scores(exercises: ModuleType):
    assert exercises.bm25_scores(["refund"], DOCS) == pytest.approx(EXPECTED)
    # A repeated query token counts twice; unknown tokens add nothing.
    doubled = exercises.bm25_scores(["refund", "refund", "zzz"], DOCS)
    assert doubled == pytest.approx([2 * s for s in EXPECTED])
    assert exercises.bm25_scores(["refund"], []) == []
    # b=0 turns off length normalization: same tf -> same score regardless of length.
    flat = exercises.bm25_scores(["x"], [["x"], ["x", "y", "z", "w"], ["y"]], b=0.0)
    assert flat[0] == pytest.approx(flat[1])


def test_reciprocal_rank_fusion(exercises: ModuleType):
    fused = exercises.reciprocal_rank_fusion([["a", "b", "c"], ["d", "b", "c"]], k=60)
    scores = dict(fused)
    assert scores["b"] == pytest.approx(2 / 62)
    assert scores["a"] == pytest.approx(1 / 61)
    assert [i for i, _ in fused] == ["b", "c", "a", "d"]  # a and d tie: id order
    assert exercises.reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=1) == [
        ("a", pytest.approx(1 / 2 + 1 / 3)),
        ("b", pytest.approx(1 / 2 + 1 / 3)),
    ]
    assert len(exercises.reciprocal_rank_fusion([["a", "b", "c"]], top_n=2)) == 2
    # A duplicate in one list counts once, at its best position.
    assert dict(exercises.reciprocal_rank_fusion([["a", "a"]], k=60)) == {
        "a": pytest.approx(1 / 61)
    }
    assert exercises.reciprocal_rank_fusion([]) == []
