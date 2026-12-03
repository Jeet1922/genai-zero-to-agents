"""03.03: From n-grams to neural language models: next-token prediction.

Builds language models on the course field guide: unigram, bigram, and trigram counting models
with smoothing, generates text from them, and measures each with perplexity on held-out text.
Then trains a tiny neural model (embedding + linear layer) on the same next-word task in PyTorch.

Run it with:
    uv run python modules/03-language-models/03-ngrams-to-neural-lm/main.py
"""

import math
import random
import re
from collections import Counter, defaultdict

from common import exit_missing, run_main
from common.config import DATA_DIR
from common.utils import banner, show, step, table

try:
    import torch
    from torch import nn
except ImportError as exc:
    exit_missing(exc, "nlp")

TOKEN = re.compile(r"[a-z]+|[.,]")
SEED = 7


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class NGramModel:
    """P(word | previous n-1 words) from counts, with add-k smoothing."""

    def __init__(self, n: int, k: float = 0.1) -> None:
        self.n, self.k = n, k
        self.counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        self.vocab: list[str] = []

    def fit(self, tokens: list[str]) -> "NGramModel":
        self.vocab = sorted(set(tokens) | {"<unk>"})
        padded = ["<s>"] * (self.n - 1) + tokens
        for i in range(self.n - 1, len(padded)):
            self.counts[tuple(padded[i - self.n + 1 : i])][padded[i]] += 1
        return self

    def prob(self, context: tuple[str, ...], word: str) -> float:
        seen = self.counts.get(
            context[len(context) - (self.n - 1) :] if self.n > 1 else (), Counter()
        )
        word = word if word in self.vocab else "<unk>"
        return (seen[word] + self.k) / (sum(seen.values()) + self.k * len(self.vocab))

    def perplexity(self, tokens: list[str]) -> float:
        """exp(average negative log-probability): 'how many words is the model choosing between?'"""
        padded = ["<s>"] * (self.n - 1) + tokens
        logs = [
            math.log(self.prob(tuple(padded[i - self.n + 1 : i]), padded[i]))
            for i in range(self.n - 1, len(padded))
        ]
        return math.exp(-sum(logs) / len(logs))

    def generate(self, start: list[str], length: int, rng: random.Random) -> list[str]:
        out = list(start)
        for _ in range(length):
            context = tuple((["<s>"] * self.n + out)[-(self.n - 1) :]) if self.n > 1 else ()
            options = self.counts.get(context)
            if not options:
                break
            words, weights = zip(*options.items(), strict=True)
            out.append(rng.choices(words, weights=weights)[0])
        return out


class NeuralBigram(nn.Module):
    """Look up a learned vector for the previous word, map it to scores over the vocabulary."""

    def __init__(self, vocab_size: int, dim: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.out = nn.Linear(dim, vocab_size)

    def forward(self, prev_ids: torch.Tensor) -> torch.Tensor:
        return self.out(self.embed(prev_ids))  # logits: (batch, vocab)


def train_neural(
    train: list[str], test: list[str], steps: int = 400
) -> tuple[float, float, NeuralBigram, list[str]]:
    vocab = sorted(set(train) | {"<unk>"})
    index = {w: i for i, w in enumerate(vocab)}
    ids = lambda toks: torch.tensor([index.get(t, index["<unk>"]) for t in toks])  # noqa: E731
    x_tr, y_tr = ids(train[:-1]), ids(train[1:])
    x_te, y_te = ids(test[:-1]), ids(test[1:])
    torch.manual_seed(SEED)
    model = NeuralBigram(len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(x_tr), y_tr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        test_loss = loss_fn(model(x_te), y_te).item()
    # Cross-entropy is the mean negative log-probability, so perplexity = exp(loss).
    return math.exp(loss.item()), math.exp(test_loss), model, vocab


def main() -> None:
    banner("03.03 From n-grams to neural language models")
    tokens = tokenize((DATA_DIR / "field-guide.txt").read_text(encoding="utf-8"))
    cut = int(len(tokens) * 0.9)
    train, test = tokens[:cut], tokens[cut:]

    step(1, "The task: predict the next word")
    show("tokens (train / held-out)", f"{len(train)} / {len(test)}")
    show("vocabulary", len(set(train)))
    bigram = NGramModel(2).fit(train)
    after_the = bigram.counts[("the",)].most_common(6)
    total = sum(bigram.counts[("the",)].values())
    table(
        ["after 'the'", "count", "P(next | the)"],
        [[w, c, f"{c / total:.3f}"] for w, c in after_the],
    )

    step(2, "Generate text by sampling the next word, again and again")
    rng = random.Random(SEED)
    for n in (1, 2, 3):
        model = NGramModel(n).fit(train)
        show(f"{n}-gram", " ".join(model.generate(["a", "tent"], 14, rng)))

    step(3, "Perplexity on held-out text (lower is better)")
    rows = []
    for n in (1, 2, 3):
        model = NGramModel(n).fit(train)
        rows.append(
            [f"{n}-gram", f"{model.perplexity(train):.1f}", f"{model.perplexity(test):.1f}"]
        )
    table(["model", "train perplexity", "held-out perplexity"], rows)
    print("  Trigrams memorize the training text but have seen too few contexts to generalize.")

    step(4, "A neural bigram model: learned word vectors instead of a count table")
    train_ppl, test_ppl, neural, vocab = train_neural(train, test)
    show("parameters", sum(p.numel() for p in neural.parameters()))
    show("train / held-out perplexity", f"{train_ppl:.1f} / {test_ppl:.1f}")
    with torch.no_grad():
        probs = torch.softmax(neural(torch.tensor([vocab.index("the")])), dim=-1)[0]
    top = torch.topk(probs, 5)
    show(
        "neural P(next | the), top 5",
        [(vocab[i], round(float(p), 3)) for p, i in zip(top.values, top.indices, strict=True)],
    )
    print(
        "  An LLM is this same next-token predictor, with a far longer context and billions of parameters."
    )


if __name__ == "__main__":
    run_main(main)
