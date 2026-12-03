from types import ModuleType

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def test_autograd_matches_manual_backprop(lesson):
    m = lesson("main.py")
    torch.manual_seed(1)
    x_tr, _, y_tr, _ = m.load_tensors()
    model = m.make_model()
    nn.BCEWithLogitsLoss()(model(x_tr[:16]).squeeze(1), y_tr[:16]).backward()
    l1, l2 = model[0], model[2]
    manual = m.manual_gradients(
        l1.weight.detach().numpy().T.astype(np.float64),
        l1.bias.detach().numpy().astype(np.float64),
        l2.weight.detach().numpy().T.astype(np.float64),
        l2.bias.detach().numpy().astype(np.float64),
        x_tr[:16].numpy().astype(np.float64),
        y_tr[:16].numpy().astype(np.float64),
    )
    np.testing.assert_allclose(l1.weight.grad.numpy().T, manual["w1"], atol=1e-5)
    np.testing.assert_allclose(l2.bias.grad.numpy(), manual["b2"], atol=1e-5)


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    out = capsys.readouterr().out
    assert "[Step 4]" in out and "reloaded accuracy" in out


def test_count_parameters(exercises: ModuleType):
    model = nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 1))
    assert exercises.count_parameters(model) == 30 * 16 + 16 + 16 + 1
    for p in model[0].parameters():
        p.requires_grad = False
    assert exercises.count_parameters(model) == 17
    assert exercises.count_parameters(model, trainable_only=False) == 513


def test_ticket_mlp(exercises: ModuleType):
    model = exercises.TicketMLP(n_in=10, hidden=8, dropout=0.5)
    out = model(torch.randn(4, 10))
    assert out.shape == (4, 3)
    model.eval()
    x = torch.randn(2, 10)
    assert torch.equal(model(x), model(x))  # dropout is off in eval mode
    assert any(isinstance(layer, nn.Dropout) for layer in model.modules())


def test_train_one_epoch_reduces_loss(exercises: ModuleType):
    torch.manual_seed(0)
    x = torch.randn(256, 5)
    y = (x[:, 0] + x[:, 1] > 0).long() + (x[:, 2] > 1).long()  # 3 classes
    loader = DataLoader(TensorDataset(x, y), batch_size=50, shuffle=True)  # last batch is smaller
    model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    losses = [
        exercises.train_one_epoch(model, loader, opt, nn.CrossEntropyLoss()) for _ in range(15)
    ]
    assert losses[-1] < losses[0] * 0.5
    assert model.training
