from types import ModuleType

import numpy as np
import pytest


def test_cosine_and_centroids(lesson):
    m = lesson("main.py")
    assert m.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert m.cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    names, cents = m.centroids(np.array([[1.0, 0], [0.8, 0.2], [0, 1.0]]), ["a", "a", "b"])
    assert names == ["a", "b"]
    np.testing.assert_allclose(np.linalg.norm(cents, axis=1), 1.0)


def test_main_runs_with_fake_embedder(lesson, capsys, fake_embedder):
    lesson("main.py").main(embedder=fake_embedder)  # offline: no model download
    assert "accuracy on new phrasing" in capsys.readouterr().out


def test_cosine_exercise(exercises: ModuleType):
    assert exercises.cosine([3, 4], [6, 8]) == pytest.approx(1.0)
    assert exercises.cosine([1, 2], [-1, -2]) == pytest.approx(-1.0)
    assert exercises.cosine([0, 0], [1, 1]) == 0.0


def test_similarity_matrix(exercises: ModuleType):
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    b = np.array([[3.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    out = exercises.similarity_matrix(a, b)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out[:, :2], [[1.0, 2**-0.5], [0.0, 2**-0.5]], atol=1e-9)


def test_knn_classify(exercises: ModuleType):
    train = np.array([[1, 0.1], [0.9, 0.2], [0.1, 1], [0.2, 0.9], [0.15, 0.95]])
    labels = ["billing", "billing", "shipping", "shipping", "shipping"]
    assert exercises.knn_classify(train, labels, np.array([[1, 0], [0, 1]]), k=3) == [
        "billing",
        "shipping",
    ]
    # a point between the clusters: its two nearest neighbors are both billing
    assert exercises.knn_classify(train, labels, np.array([[0.6, 0.5]]), k=2) == ["billing"]
