from types import ModuleType

import numpy as np
import pytest

LOGITS = np.array([3.1, 2.9, 1.8, 1.5, 1.2, 0.9, 0.3, -1.0, -2.0])


def test_temperature_sharpens_and_flattens(lesson):
    m = lesson("main.py")
    cold, hot = m.softmax_t(LOGITS, 0.2), m.softmax_t(LOGITS, 1.5)
    assert cold.max() > hot.max()
    np.testing.assert_allclose([cold.sum(), hot.sum()], 1.0)


def test_top_p_keeps_smallest_covering_set(lesson):
    m = lesson("main.py")
    base = m.softmax_t(LOGITS, 1.0)
    kept = m.top_p(base, 0.9) > 0
    order = np.argsort(base)[::-1]
    assert base[kept].sum() >= 0.9
    assert base[order[: kept.sum() - 1]].sum() < 0.9


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 6]" in capsys.readouterr().out


def test_apply_temperature(exercises: ModuleType):
    np.testing.assert_allclose(exercises.apply_temperature(np.array([1.0, 1.0]), 0.5), [0.5, 0.5])
    assert exercises.apply_temperature(np.array([0.2, 3.0, 3.0]), 0).tolist() == [0, 1, 0]
    assert exercises.apply_temperature(LOGITS * 1000, 1.0).sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        exercises.apply_temperature(LOGITS, -1)


def test_nucleus(exercises: ModuleType):
    probs = np.array([0.5, 0.3, 0.15, 0.05])
    np.testing.assert_allclose(exercises.nucleus(probs, 0.8), [0.5 / 0.8, 0.3 / 0.8, 0, 0])
    np.testing.assert_allclose(
        exercises.nucleus(probs, 0.81), [0.5, 0.3, 0.15, 0] / np.float64(0.95)
    )
    np.testing.assert_allclose(exercises.nucleus(probs, 1.0), probs)


def test_sample(exercises: ModuleType):
    rng = np.random.default_rng(0)
    assert exercises.sample(LOGITS, 0, None, None, rng) == 0
    draws = {exercises.sample(LOGITS, 1.0, 2, None, rng) for _ in range(200)}
    assert draws == {0, 1}
    draws = [exercises.sample(LOGITS, 5.0, None, None, rng) for _ in range(500)]
    assert len(set(draws)) >= 7  # high temperature explores the tail
    first = [exercises.sample(LOGITS, 1.0, None, 0.9, np.random.default_rng(42)) for _ in range(3)]
    again = [exercises.sample(LOGITS, 1.0, None, 0.9, np.random.default_rng(42)) for _ in range(3)]
    assert first == again  # same seed, same draws
