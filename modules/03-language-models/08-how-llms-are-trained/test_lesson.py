import math
from types import ModuleType

import pytest


def test_majority_vote_improves_accuracy(lesson):
    m = lesson("main.py")
    assert m.majority_vote_accuracy(0.6, 1) == pytest.approx(0.6)
    assert m.majority_vote_accuracy(0.6, 25) > m.majority_vote_accuracy(0.6, 5) > 0.6
    assert m.majority_vote_accuracy(0.4, 25) < 0.4  # voting amplifies a wrong majority too


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 5]" in capsys.readouterr().out


def test_masked_mean_loss(exercises: ModuleType):
    assert exercises.masked_mean_loss([5.0, 4.0, 1.0, 3.0], [0, 0, 1, 1]) == 2.0
    for losses, mask in (([1.0], [0]), ([1.0, 2.0], [1])):
        with pytest.raises(ValueError):
            exercises.masked_mean_loss(losses, mask)


def test_preference_loss(exercises: ModuleType):
    assert exercises.preference_loss(1.0, 1.0) == pytest.approx(math.log(2))
    assert exercises.preference_loss(2.0, -1.0) == pytest.approx(-math.log(1 / (1 + math.exp(-3))))
    assert exercises.preference_loss(1000.0, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert exercises.preference_loss(0.0, 1000.0) == pytest.approx(1000.0)


def test_dpo_loss(exercises: ModuleType):
    assert exercises.dpo_loss(-42, -40, -42, -40) == pytest.approx(math.log(2))
    better = exercises.dpo_loss(-38, -46, -42, -40)
    assert better < math.log(2)
    assert better == pytest.approx(math.log1p(math.exp(-1.0)))
    assert exercises.dpo_loss(-38, -46, -42, -40, beta=0.5) < better
