from collections.abc import Sequence
from types import ModuleType

import numpy as np
import pytest

from common.docs import Passage
from common.llm import FakeEmbedder


class CountingEmbedder(FakeEmbedder):
    """FakeEmbedder that records every batch it is asked to embed."""

    def __init__(self) -> None:
        super().__init__(dimension=32)
        self.batches: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return super().embed(texts)


def test_disk_cache_round_trip(lesson, tmp_path, fake_embedder):
    m = lesson("main.py")
    texts = ["Returns are accepted within 60 days.", "Gift cards never expire."]
    first, hit_first = m.load_or_embed(fake_embedder, texts, tmp_path)
    second, hit_second = m.load_or_embed(fake_embedder, texts, tmp_path)
    assert (hit_first, hit_second) == (False, True)
    np.testing.assert_allclose(first, second)
    assert first.dtype == np.float32 and first.shape == (2, fake_embedder.dimension)
    # a different text list gets a different cache file
    assert m.cache_path(tmp_path, "m", texts) != m.cache_path(tmp_path, "m", texts[:1])
    assert m.cache_path(tmp_path, "m", ["ab", "c"]) != m.cache_path(tmp_path, "m", ["a", "bc"])


def test_long_text_and_normalize(lesson):
    m = lesson("main.py")
    passages = [Passage("a.md", "s", "one two three", f"a.md#{i}") for i in range(5)]
    assert len(m.long_text(passages, 0, 7).split()) == 9
    out = m.normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0]])


def test_main_runs_with_fake_embedder(lesson, capsys, tmp_path, fake_embedder):
    lesson("main.py").main(embedder=fake_embedder, cache_dir=tmp_path)  # offline, no download
    out = capsys.readouterr().out
    assert "HIT" in out and "speedup from batching" in out
    assert "skipped" in out  # GENAI_PROVIDER=fake in tests, so the Ollama step is skipped


def test_bytes_needed(exercises: ModuleType):
    assert exercises.bytes_needed(1000, 384) == 1_536_000
    assert exercises.bytes_needed(1000, 384, "float16") == 768_000
    assert exercises.bytes_needed(10, 384, "int8") == 3840
    assert exercises.bytes_needed(3, 3, "binary") == 2  # 9 bits -> 2 bytes
    with pytest.raises(ValueError):
        exercises.bytes_needed(10, 10, "float128")
    with pytest.raises(ValueError):
        exercises.bytes_needed(-1, 10)


def test_batched_and_embed_in_batches(exercises: ModuleType):
    assert list(exercises.batched(["a", "b", "c"], 2)) == [["a", "b"], ["c"]]
    assert list(exercises.batched([], 4)) == []
    with pytest.raises(ValueError):
        list(exercises.batched(["a"], 0))

    embedder = CountingEmbedder()
    texts = [f"Order HP-2076{i:02d} arrived damaged" for i in range(7)]
    vectors = exercises.embed_in_batches(embedder, texts, 3)
    assert [len(b) for b in embedder.batches] == [3, 3, 1]
    assert vectors == FakeEmbedder(dimension=32).embed(texts)


def test_embedding_cache(exercises: ModuleType):
    cache, embedder = exercises.EmbeddingCache(), CountingEmbedder()
    first = cache.get_or_compute(embedder, ["refund policy", "store hours", "refund policy"])
    assert embedder.batches == [["refund policy", "store hours"]]
    assert (cache.hits, cache.misses) == (1, 2)
    assert first[0] == first[2]

    second = cache.get_or_compute(embedder, ["store hours", "gift cards"])
    assert embedder.batches[-1] == ["gift cards"]
    assert (cache.hits, cache.misses) == (2, 3)
    assert second[0] == first[1]

    cache.get_or_compute(embedder, ["gift cards"])
    assert len(embedder.batches) == 2  # everything cached: no model call
    assert cache.key("m", "t") == cache.key("m", "t") != cache.key("other", "t")
    assert len(cache.key("m", "t")) == 64
