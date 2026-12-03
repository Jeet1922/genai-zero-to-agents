from types import ModuleType

import numpy as np
import pytest


def test_backprop_matches_numerical_gradients(lesson):
    m = lesson("main.py")
    x_tr, _, y_tr, _ = m.load_data()
    net = m.TwoLayerNet.create(30, 8, seed=3)
    p, cache = net.forward(x_tr[:20])
    grads = net.backward(y_tr[:20], p, cache)
    for name, index in [("w1", (1, 2)), ("b1", (4,)), ("w2", (3, 0)), ("b2", (0,))]:
        assert grads[name][index] == pytest.approx(
            m.numerical_grad(net, x_tr[:20], y_tr[:20], name, index), abs=1e-6
        )


def test_training_reaches_high_accuracy(lesson):
    m = lesson("main.py")
    x_tr, x_te, y_tr, y_te = m.load_data()
    net = m.TwoLayerNet.create(30, 16)
    history = m.train(net, x_tr, y_tr, lr=0.5, epochs=500)
    assert history[-1][1] < history[0][1] / 5
    p, _ = net.forward(x_te)
    assert ((p >= 0.5) == y_te).mean() > 0.94


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 5]" in capsys.readouterr().out


def test_tanh_and_grad(exercises: ModuleType):
    z = np.array([-2.0, 0.0, 0.5])
    value, grad = exercises.tanh_and_grad(z)
    np.testing.assert_allclose(value, np.tanh(z))
    eps = 1e-6
    np.testing.assert_allclose(grad, (np.tanh(z + eps) - np.tanh(z - eps)) / (2 * eps), rtol=1e-6)


def test_softmax(exercises: ModuleType):
    out = exercises.softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]]))
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    np.testing.assert_allclose(out[1], [1 / 3] * 3)
    assert out[0, 2] > out[0, 1] > out[0, 0]
    assert np.isfinite(out).all()


def test_linear_layer_backward(exercises: ModuleType):
    rng = np.random.default_rng(0)
    x, w, b = rng.normal(size=(5, 4)), rng.normal(size=(4, 3)), rng.normal(size=3)
    target = rng.normal(size=(5, 3))

    def loss(x_, w_, b_):  # L = 0.5 * sum((xw + b - target)^2), so dL/dout = out - target
        return 0.5 * np.sum((x_ @ w_ + b_ - target) ** 2)

    grad_out = x @ w + b - target
    dx, dw, db = exercises.linear_layer_backward(x, w, grad_out)
    assert dx.shape == x.shape and dw.shape == w.shape and db.shape == b.shape
    eps = 1e-6
    e = np.zeros_like(w)
    e[2, 1] = eps
    assert dw[2, 1] == pytest.approx((loss(x, w + e, b) - loss(x, w - e, b)) / (2 * eps), rel=1e-5)
    ex = np.zeros_like(x)
    ex[3, 0] = eps
    assert dx[3, 0] == pytest.approx(
        (loss(x + ex, w, b) - loss(x - ex, w, b)) / (2 * eps), rel=1e-5
    )
    eb = np.zeros_like(b)
    eb[1] = eps
    assert db[1] == pytest.approx((loss(x, w, b + eb) - loss(x, w, b - eb)) / (2 * eps), rel=1e-5)
