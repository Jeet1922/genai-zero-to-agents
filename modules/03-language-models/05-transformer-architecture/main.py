"""03.05: The Transformer architecture end-to-end: a tiny decoder-only language model.

Builds a GPT-style model in about 100 lines of PyTorch: token embeddings, sinusoidal positional
encoding, causal multi-head self-attention, a feed-forward network, residual connections, and
layer normalization. Traces tensor shapes through one forward pass, proves the model cannot
see the future, trains it on the course field guide (character level, CPU), and samples text.

Run it with:
    uv run python modules/03-language-models/05-transformer-architecture/main.py
"""

import math
import time

from common import exit_missing, run_main
from common.config import DATA_DIR
from common.utils import banner, show, step, table

try:
    import torch
    import torch.nn.functional as F  # noqa: N812
    from torch import nn
except ImportError as exc:
    exit_missing(exc, "nlp")

BLOCK, D_MODEL, HEADS, LAYERS, SEED = 64, 64, 4, 2, 0


def sinusoidal_positions(n: int, d: int) -> torch.Tensor:
    """PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(...): a unique wave pattern per position."""
    pos = torch.arange(n).unsqueeze(1)
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2) / d)
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)  # one matrix computes Q, K and V together
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        # (b, n, d) -> (b, heads, n, d/heads): each head attends independently
        q, k, v = (t.view(b, n, self.heads, d // self.heads).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(d // self.heads)
        mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=x.device))
        weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(b, n, d)  # concatenate the heads
        return self.proj(out)


class Block(nn.Module):
    """Pre-norm Transformer block: x + attention(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # tokens exchange information
        return x + self.mlp(self.ln2(x))  # each token is processed on its own


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab: int,
        d: int = D_MODEL,
        heads: int = HEADS,
        layers: int = LAYERS,
        block: int = BLOCK,
    ) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.register_buffer("pos", sinusoidal_positions(block, d))
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)  # scores over the vocabulary for the next token

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok(ids) + self.pos[: ids.shape[1]]
        return self.head(self.ln_f(self.blocks(x)))  # (batch, seq, vocab) logits

    @torch.no_grad()
    def generate(
        self, ids: torch.Tensor, new_tokens: int, temperature: float = 0.8
    ) -> torch.Tensor:
        for _ in range(new_tokens):
            logits = self(ids[:, -BLOCK:])[:, -1] / temperature  # only the last position matters
            ids = torch.cat([ids, torch.multinomial(logits.softmax(-1), 1)], dim=1)
        return ids


def load_corpus() -> tuple[torch.Tensor, list[str]]:
    text = (DATA_DIR / "field-guide.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    index = {c: i for i, c in enumerate(chars)}
    return torch.tensor([index[c] for c in text]), chars


def batches(
    data: torch.Tensor, size: int, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(data) - BLOCK - 1, (size,), generator=gen)
    x = torch.stack([data[s : s + BLOCK] for s in starts])
    return x, torch.stack([data[s + 1 : s + BLOCK + 1] for s in starts])  # targets: shifted by one


def train(
    model: MiniGPT, data: torch.Tensor, steps: int, gen: torch.Generator
) -> list[tuple[int, float]]:
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    history = []
    for i in range(steps + 1):
        x, y = batches(data, 32, gen)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if i % max(1, steps // 5) == 0:
            history.append((i, loss.item()))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return history


def main(steps: int = 1500) -> None:
    banner("03.05 The Transformer architecture")
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    data, chars = load_corpus()
    model = MiniGPT(len(chars))

    step(1, "The model")
    show("vocabulary (characters)", len(chars))
    show("context length / width / heads / layers", f"{BLOCK} / {D_MODEL} / {HEADS} / {LAYERS}")
    show("parameters", f"{sum(p.numel() for p in model.parameters()):,}")

    step(2, "Shapes through one forward pass (batch 2, 64 tokens)")
    x, _ = batches(data, 2, gen)
    rows = [["token ids", tuple(x.shape)]]
    h = model.tok(x) + model.pos[: x.shape[1]]
    rows.append(["embeddings + positions", tuple(h.shape)])
    for i, block in enumerate(model.blocks):
        h = block(h)
        rows.append([f"after block {i + 1}", tuple(h.shape)])
    rows.append(["logits (one score per vocab item)", tuple(model.head(model.ln_f(h)).shape)])
    table(["stage", "shape"], rows)

    step(3, "Causality check: changing a later token never changes earlier outputs")
    probe = x[:1].clone()
    before = model(probe)
    probe[0, 40] = (probe[0, 40] + 1) % len(chars)
    after = model(probe)
    show(
        "max change at positions 0-39", f"{(after[0, :40] - before[0, :40]).abs().max().item():.1e}"
    )
    show(
        "max change at positions 40-63",
        f"{(after[0, 40:] - before[0, 40:]).abs().max().item():.2f}",
    )

    step(4, f"Train for {steps} steps (next-character prediction)")
    start = time.perf_counter()
    history = train(model, data, steps, gen)
    table(["step", "loss"], [[i, f"{loss:.3f}"] for i, loss in history])
    show("uniform-guess loss", f"{math.log(len(chars)):.3f} = ln(vocab)")
    show(
        "training time",
        f"{time.perf_counter() - start:.1f} s on {'GPU' if torch.cuda.is_available() else 'CPU'}",
    )

    step(5, "Sample text, one character at a time")
    prompt = "Choosing a "
    ids = torch.tensor([[chars.index(c) for c in prompt]])
    out = model.generate(ids, 160, temperature=0.8)
    print("  " + "".join(chars[i] for i in out[0].tolist()).replace("\n", " "))


if __name__ == "__main__":
    run_main(main)
