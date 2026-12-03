from types import ModuleType

import numpy as np
import torch
from torch import nn


def test_model_is_causal_and_trains(lesson):
    m = lesson("main.py")
    torch.manual_seed(0)
    data, chars = m.load_corpus()
    model = m.MiniGPT(len(chars))
    ids = data[:64].unsqueeze(0).clone()
    before = model(ids)
    ids[0, 50] = (ids[0, 50] + 1) % len(chars)
    assert torch.allclose(model(ids)[0, :50], before[0, :50], atol=1e-6)
    history = m.train(model, data, steps=60, gen=torch.Generator().manual_seed(0))
    assert history[-1][1] < history[0][1] - 0.5


def test_main_runs_quickly(lesson, capsys):
    lesson("main.py").main(steps=20)
    assert "[Step 5]" in capsys.readouterr().out


def test_block_parameter_count(exercises: ModuleType, lesson):
    block = lesson("main.py").Block(64, 4)
    assert exercises.block_parameter_count(64) == sum(p.numel() for p in block.parameters())


def test_sinusoidal_positions(exercises: ModuleType, lesson):
    pe = exercises.sinusoidal_positions(10, 8)
    assert pe.shape == (10, 8)
    np.testing.assert_allclose(pe, lesson("main.py").sinusoidal_positions(10, 8).numpy(), atol=1e-6)
    np.testing.assert_allclose(pe[0], [0, 1] * 4)


def test_layer_norm_matches_torch(exercises: ModuleType):
    x = np.random.default_rng(0).normal(size=(3, 5, 16))
    ln = nn.LayerNorm(16)
    with torch.no_grad():
        ln.weight.uniform_(0.5, 1.5)
        ln.bias.uniform_(-0.2, 0.2)
        expected = ln(torch.tensor(x, dtype=torch.float32)).numpy()
    got = exercises.layer_norm(x, ln.weight.detach().numpy(), ln.bias.detach().numpy())
    np.testing.assert_allclose(got, expected, atol=1e-5)
