from collections import Counter
from types import ModuleType

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier


def test_split_sizes_and_stratification(lesson):
    m = lesson("main.py")
    data = load_breast_cancer()
    parts = m.three_way_split(data.data, data.target)
    sizes = [len(p) for p in parts[3:]]
    assert sum(sizes) == 569 and sizes[0] > sizes[1]
    shares = [p.mean() for p in parts[3:]]
    assert max(shares) - min(shares) < 0.03


def test_unlimited_tree_overfits(lesson):
    m = lesson("main.py")
    data = load_breast_cancer()
    x_tr, x_val, _, y_tr, y_val, _ = m.three_way_split(data.data, data.target)
    tree = DecisionTreeClassifier(random_state=0).fit(x_tr, y_tr)
    assert tree.score(x_tr, y_tr) == 1.0
    assert tree.score(x_val, y_val) < 0.97


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 6]" in capsys.readouterr().out


Y_TRUE = ["spam", "ham", "spam", "spam", "ham", "ham"]
Y_PRED = ["spam", "spam", "ham", "spam", "ham", "ham"]


def test_confusion_counts(exercises: ModuleType):
    assert exercises.confusion_counts(Y_TRUE, Y_PRED, "spam") == {
        "tp": 2,
        "fp": 1,
        "fn": 1,
        "tn": 2,
    }


def test_precision_recall_f1(exercises: ModuleType):
    p, r, f = exercises.precision_recall_f1(Y_TRUE, Y_PRED, "spam")
    assert (p, r, f) == (pytest.approx(2 / 3), pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert exercises.precision_recall_f1(["a", "a"], ["b", "b"], "a") == (0.0, 0.0, 0.0)


def test_stratified_split(exercises: ModuleType):
    labels = ["urgent"] * 20 + ["low"] * 80
    train, val, test = exercises.stratified_split(labels, seed=1)
    assert sorted(train + val + test) == list(range(100))
    assert (len(train), len(val), len(test)) == (60, 20, 20)
    for part in (train, val, test):
        share = Counter(labels[i] for i in part)["urgent"] / len(part)
        assert share == pytest.approx(0.2)
    assert exercises.stratified_split(labels, seed=1) == (train, val, test)
    with pytest.raises(ValueError):
        exercises.stratified_split(labels, fractions=(0.5, 0.2, 0.2))
    assert np.array_equal(sorted(train), train)
