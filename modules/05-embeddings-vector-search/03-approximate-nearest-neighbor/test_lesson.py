from types import ModuleType

import numpy as np
import pytest

CHAIN = [[1], *[[i - 1, i + 1] for i in range(1, 9)], [8]]  # 0 - 1 - 2 - ... - 9
LINE = np.arange(10, dtype=np.float64).reshape(-1, 1)


def easy_dataset(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """300 random points in the unit square plus 50 queries and their true nearest points."""
    rng = np.random.default_rng(seed)
    points, queries = rng.random((300, 2)), rng.random((50, 2))
    truth = np.argmin(((queries[:, None, :] - points[None, :, :]) ** 2).sum(axis=2), axis=1)
    return points, queries, truth


def test_make_dataset(lesson):
    m = lesson("main.py")
    base, queries = m.make_dataset(500, 10, d=32, n_centers=5)
    assert base.shape == (500, 32) and queries.shape == (10, 32)
    assert base.dtype == np.float32 and base.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(np.linalg.norm(base, axis=1), 1.0, atol=1e-5)


def test_lesson_recall(lesson):
    m = lesson("main.py")
    approx = np.array([[1, 2, -1], [5, 6, 7]])
    exact = np.array([[1, 2, 3], [7, 8, 9]])
    assert m.recall_at_k(approx, exact, k=3) == pytest.approx(0.5)


def test_lesson_greedy_search_on_easy_data(lesson):
    m = lesson("main.py")
    points, queries, truth = easy_dataset()
    graph = m.build_knn_graph(points, 12)
    rng = np.random.default_rng(1)
    found = [m.greedy_search(graph, points, q, int(rng.integers(300)), 300)[0] for q in queries]
    assert np.mean(np.array(found) == truth) >= 0.8
    assert m.greedy_search(CHAIN, LINE, np.array([7.2]), 0, 100) == (7, 16)


def test_main_runs_small(lesson, capsys, fake_embedder):
    m = lesson("main.py")
    m.main(n_vectors=2_000, n_queries=20, graph_points=300, embedder=fake_embedder)
    out = capsys.readouterr().out
    assert "HNSW" in out and "IVFFlat" in out and "same top-5" in out and "recall@1" in out


def test_recall_at_k(exercises: ModuleType):
    approx = np.array([[1, 2, -1], [5, 6, 7]])
    exact = np.array([[1, 2, 3], [7, 8, 9]])
    assert exercises.recall_at_k(approx, exact, 3) == pytest.approx(0.5)
    assert exercises.recall_at_k(np.array([[1, 2]]), np.array([[2, 3]]), 2) == pytest.approx(0.5)
    assert exercises.recall_at_k(exact, exact, 3) == pytest.approx(1.0)


def test_build_knn_graph(exercises: ModuleType):
    points = np.array([[0.0], [1.0], [3.0], [7.0]])
    graph = exercises.build_knn_graph(points, 2)
    assert graph.tolist() == [[1, 2], [0, 2], [1, 0], [2, 1]]
    with pytest.raises(ValueError):
        exercises.build_knn_graph(points, 4)
    rng = np.random.default_rng(0)
    cloud = rng.random((50, 3))
    graph = exercises.build_knn_graph(cloud, 5)
    assert graph.shape == (50, 5)
    assert all(i not in row for i, row in enumerate(graph.tolist()))
    dist = np.linalg.norm(cloud[:, None] - cloud[None, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    assert graph[:, 0].tolist() == dist.argmin(axis=1).tolist()


def test_greedy_search(exercises: ModuleType):
    # chain 0..9: 1 for the start, 1 neighbor at node 0, then 2 per node for nodes 1..7
    assert exercises.greedy_search(CHAIN, LINE, np.array([7.2]), 0, 100) == (7, 16)
    assert exercises.greedy_search(CHAIN, LINE, np.array([7.2]), 0, 3) == (3, 6)
    assert exercises.greedy_search([[], [0]], LINE[:2], np.array([5.0]), 0, 10) == (0, 1)

    points, queries, truth = easy_dataset(seed=2)
    graph = exercises.build_knn_graph(points, 12)
    rng = np.random.default_rng(3)
    results = [
        exercises.greedy_search(graph, points, q, int(rng.integers(300)), 300) for q in queries
    ]
    assert np.mean([best == t for (best, _), t in zip(results, truth, strict=True)]) >= 0.8
    # far fewer distance computations than the 300 a brute-force scan needs
    assert np.mean([cost for _, cost in results]) < 300
