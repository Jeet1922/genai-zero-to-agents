from types import ModuleType

import pytest

from common.config import DATA_DIR


def test_ngram_probabilities_sum_to_one(lesson):
    m = lesson("main.py")
    model = m.NGramModel(2).fit(m.tokenize("the tent and the pack and the tent"))
    assert sum(model.prob(("the",), w) for w in model.vocab) == pytest.approx(1.0)


def test_bigram_beats_unigram_on_held_out_text(lesson):
    m = lesson("main.py")
    tokens = m.tokenize((DATA_DIR / "field-guide.txt").read_text(encoding="utf-8"))
    cut = int(len(tokens) * 0.9)
    uni = m.NGramModel(1).fit(tokens[:cut]).perplexity(tokens[cut:])
    bi = m.NGramModel(2).fit(tokens[:cut]).perplexity(tokens[cut:])
    assert bi < uni


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 4]" in capsys.readouterr().out


def test_bigram_counts(exercises: ModuleType):
    counts = exercises.bigram_counts(["the", "tent", "the", "pack", "the", "tent"])
    assert counts["the"] == {"tent": 2, "pack": 1}
    assert counts["tent"] == {"the": 1}
    assert "pack" in counts and counts["pack"]["the"] == 1


def test_next_word_probs(exercises: ModuleType):
    counts = exercises.bigram_counts(["the", "tent", "the", "pack", "the", "tent"])
    vocab = ["the", "tent", "pack"]
    probs = exercises.next_word_probs(counts, "the", vocab, k=1)
    assert probs == {
        "the": pytest.approx(1 / 6),
        "tent": pytest.approx(3 / 6),
        "pack": pytest.approx(2 / 6),
    }
    assert exercises.next_word_probs(counts, "stove", vocab)["pack"] == pytest.approx(1 / 3)


def test_perplexity(exercises: ModuleType):
    assert exercises.perplexity([0.25] * 10) == pytest.approx(4.0)
    assert exercises.perplexity([1.0, 1.0]) == pytest.approx(1.0)
    for bad in ([], [0.5, 0.0]):
        with pytest.raises(ValueError):
            exercises.perplexity(bad)
