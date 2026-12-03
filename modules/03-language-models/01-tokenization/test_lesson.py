from types import ModuleType

import pytest

from common.config import DATA_DIR

CORPUS = (DATA_DIR / "field-guide.txt").read_text(encoding="utf-8")


def test_bpe_round_trip_and_compression(lesson):
    m = lesson("main.py")
    bpe = m.ByteBPE()
    bpe.train(CORPUS, num_merges=150)
    for text in ["Pitch your tent.", "Reißverschluss kaputt", "emoji 🏕️ ok", ""]:
        assert bpe.decode(bpe.encode(text)) == text
    assert len(bpe.encode(CORPUS)) < len(CORPUS.encode("utf-8")) / 2


def test_main_runs(lesson, capsys, monkeypatch):
    m = lesson("main.py")
    monkeypatch.setattr(m, "try_tiktoken", lambda: None)  # no downloads in offline tests
    monkeypatch.setattr(m, "try_hf_tokenizer", lambda: None)
    m.main()
    assert "[Step 5]" in capsys.readouterr().out


def test_most_common_pair(exercises: ModuleType):
    assert exercises.most_common_pair([1, 2, 3, 1, 2]) == (1, 2)
    assert exercises.most_common_pair([5, 6, 7, 8]) == (5, 6)
    assert exercises.most_common_pair([9]) is None


def test_train_bpe(exercises: ModuleType):
    merges = exercises.train_bpe("aaab aaab", 10)
    assert list(merges.values()) == list(range(256, 256 + len(merges)))
    assert next(iter(merges)) == (97, 97)  # "aa" is most common first
    assert len(merges) < 10  # stops when no pair repeats


@pytest.mark.parametrize("text", ["the tent the tent the tarp", "Nähte undicht", "🏕️🏕️", "x"])
def test_encode_decode_round_trip(exercises: ModuleType, text):
    merges = exercises.train_bpe(CORPUS, 100)
    ids = exercises.encode(text, merges)
    assert exercises.decode(ids, merges) == text


def test_encode_compresses_seen_words(exercises: ModuleType):
    merges = exercises.train_bpe(CORPUS, 200)
    assert len(exercises.encode("the tent", merges)) < 6
