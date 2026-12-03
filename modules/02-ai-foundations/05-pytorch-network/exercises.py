"""02.05 exercises: PyTorch modules and the training loop. Run the checks with:

uv run pytest modules/02-ai-foundations/05-pytorch-network --target=exercises
"""

import torch
from torch import nn
from torch.utils.data import DataLoader


# Exercise 1 (easy)
def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Total number of scalar parameters. With trainable_only, skip those with requires_grad=False.
    Hint: p.numel() for p in model.parameters().
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
class TicketMLP(nn.Module):
    """A 3-class classifier: Linear(n_in, hidden) -> ReLU -> Dropout(p) -> Linear(hidden, 3).
    forward(x) returns raw logits of shape (batch, 3) (no softmax: CrossEntropyLoss does it).
    """

    def __init__(self, n_in: int, hidden: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        raise NotImplementedError("TODO: exercise 2")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def train_one_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, loss_fn: nn.Module
) -> float:
    """One pass over `loader`: put the model in train mode, and for each batch
    zero the gradients, compute the loss, backpropagate, and step the optimizer.
    Return the mean loss per EXAMPLE (weight each batch loss by its batch size).
    """
    raise NotImplementedError("TODO: exercise 3")
