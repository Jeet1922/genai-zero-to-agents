from types import ModuleType

import numpy as np
import pytest

RNG = np.random.default_rng(42)
X = RNG.normal(size=(5, 8))
WS = [RNG.normal(scale=0.3, size=(8, 8)) for _ in range(4)]


def test_attention_rows_sum_to_one_and_mask_blocks_future(lesson):
    m = lesson("main.py")
    out, w = m.attention(X, X, X, m.causal_mask(5))
    np.testing.assert_allclose(w.sum(axis=-1), 1.0)
    assert np.all(w[np.triu_indices(5, k=1)] == 0)
    assert out.shape == (5, 8)


def test_multi_head_matches_reference_solution(lesson, exercises: ModuleType):
    m = lesson("main.py")
    mine, _ = m.multi_head(X, *WS, heads=2)
    np.testing.assert_allclose(mine, exercises.multi_head_attention(X, *WS, heads=2), atol=1e-12)


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 6]" in capsys.readouterr().out


def test_causal_mask(exercises: ModuleType):
    assert exercises.causal_mask(3).tolist() == [
        [True, False, False],
        [True, True, False],
        [True, True, True],
    ]


def test_scaled_dot_product_attention(exercises: ModuleType):
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    k = np.array([[10.0, 0.0], [0.0, 10.0]])
    v = np.array([[1.0, 2.0], [3.0, 4.0]])
    out, w = exercises.scaled_dot_product_attention(q, k, v)
    assert w[0, 0] > 0.99 and w[1, 1] > 0.99  # each query matches "its" key
    np.testing.assert_allclose(out, w @ v)
    _, masked = exercises.scaled_dot_product_attention(q, k, v, exercises.causal_mask(2))
    assert masked[0, 1] == 0.0 and masked[0, 0] == pytest.approx(1.0)
    big = exercises.scaled_dot_product_attention(q * 1e4, k, v)[1]
    assert np.isfinite(big).all()


def test_multi_head_attention(exercises: ModuleType):
    out = exercises.multi_head_attention(X, *WS, heads=4)
    assert out.shape == (5, 8)
    one_head = exercises.multi_head_attention(X, *WS, heads=1)
    q, k, v = X @ WS[0], X @ WS[1], X @ WS[2]
    expected = exercises.scaled_dot_product_attention(q, k, v)[0] @ WS[3]
    np.testing.assert_allclose(one_head, expected)
    with pytest.raises(ValueError):
        exercises.multi_head_attention(X, *WS, heads=3)
