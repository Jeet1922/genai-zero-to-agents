from types import ModuleType

import numpy as np
import pytest


def test_training_recovers_true_parameters(lesson):
    m = lesson("main.py")
    x, y = m.make_shipments()
    w, b, _ = m.train(x, y, lr=0.002, epochs=20000)
    assert w[0] == pytest.approx(m.TRUE_PER_KG, abs=0.1)
    assert w[1] == pytest.approx(m.TRUE_PER_100KM, abs=0.1)
    assert b == pytest.approx(m.TRUE_BASE, abs=0.8)


def test_large_learning_rate_diverges(lesson):
    m = lesson("main.py")
    x, y = m.make_shipments()
    _, _, hist = m.train(x, y, lr=0.009, epochs=300, log_every=300)
    assert not np.isfinite(hist[-1][1])


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 5]" in capsys.readouterr().out


def test_mae(exercises: ModuleType):
    assert exercises.mae(np.array([1.0, 2.0, 5.0]), np.array([1.0, 4.0, 2.0])) == pytest.approx(
        5 / 3
    )


def test_mse_gradients_match_finite_differences(exercises: ModuleType):
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=50), rng.normal(size=50)
    w, b, eps = 0.7, -0.3, 1e-6

    def loss(w_: float, b_: float) -> float:
        return float(np.mean((w_ * x + b_ - y) ** 2))

    dw, db = exercises.mse_gradients(w, b, x, y)
    assert dw == pytest.approx((loss(w + eps, b) - loss(w - eps, b)) / (2 * eps), rel=1e-5)
    assert db == pytest.approx((loss(w, b + eps) - loss(w, b - eps)) / (2 * eps), rel=1e-5)


def test_fit_line(exercises: ModuleType):
    x = np.linspace(0, 5, 40)
    y = 3.0 * x - 2.0
    w, b, ran = exercises.fit_line(x, y, lr=0.02, epochs=20000)
    assert (w, b) == (pytest.approx(3.0, abs=1e-3), pytest.approx(-2.0, abs=1e-3))
    assert ran < 20000
    with pytest.raises(ValueError, match="diverged"):
        exercises.fit_line(x, y, lr=1.0, epochs=1000)
