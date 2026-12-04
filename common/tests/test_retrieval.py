from common.docs import Passage
from common.llm import FakeEmbedder
from common.retrieval import DenseIndex, recall_at_k, reciprocal_rank


def test_dense_index_ranks_word_overlap_first() -> None:
    passages = [
        Passage("returns.md", "Window", "Unused items can be returned within 60 days.", "r#0"),
        Passage("stove.md", "Safety", "Never cook inside a tent with a stove.", "s#0"),
    ]
    hits = DenseIndex(FakeEmbedder(), passages).search("How many days to return unused items?", k=2)
    assert hits[0].passage.doc == "returns.md" and hits[0].score >= hits[1].score


def test_metrics() -> None:
    assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert recall_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert reciprocal_rank(["a"], {"z"}) == 0.0
