"""03.01: Text as numbers: tokenization (BPE) and why token counts drive cost and context limits.

Trains a byte-level BPE tokenizer from scratch on the course field guide, then compares it with
production tokenizers: OpenAI's tiktoken (o200k_base) and a Hugging Face tokenizer (GPT-2).
Counts tokens for different kinds of text and converts token counts into cost and context-window
usage for the 500 support tickets.

Run it with:
    uv run python modules/03-language-models/01-tokenization/main.py
"""

import csv
import itertools
from collections import Counter

from common import run_main
from common.config import DATA_DIR
from common.utils import banner, show, step, table

Pair = tuple[int, int]
PRICE_PER_MILLION_INPUT = 0.15  # USD, an illustrative small-model price; check your provider


# --- BPE from scratch --------------------------------------------------------------------
def pair_counts(ids: list[int]) -> Counter[Pair]:
    return Counter(itertools.pairwise(ids))


def merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in ids with new_id."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteBPE:
    """Byte-level BPE: start from the 256 byte values, repeatedly merge the most frequent pair."""

    def __init__(self) -> None:
        self.merges: dict[Pair, int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, num_merges: int) -> list[tuple[str, int]]:
        ids = list(text.encode("utf-8"))
        learned = []
        for k in range(num_merges):
            counts = pair_counts(ids)
            if not counts:
                break
            pair, count = counts.most_common(1)[0]
            new_id = 256 + k
            ids = merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            learned.append((self.vocab[new_id].decode("utf-8", "replace"), count))
        return learned

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the earliest-learned merge available, the same order used in training.
            pair = min(pair_counts(ids), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


def try_tiktoken() -> object | None:
    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base")  # downloads a small file on first use
    except Exception as err:  # missing package or no network: explain and continue
        print(
            f"  (tiktoken unavailable: {type(err).__name__}. Needs the nlp group and one download.)"
        )
        return None


def try_hf_tokenizer() -> object | None:
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_pretrained("openai-community/gpt2")
    except Exception as err:
        print(f"  (Hugging Face tokenizer unavailable: {type(err).__name__}.)")
        return None


def main() -> None:
    banner("03.01 Tokenization")
    corpus = (DATA_DIR / "field-guide.txt").read_text(encoding="utf-8")

    step(1, "Text is bytes first")
    sample = "Seam leaking"
    show("text", repr(sample))
    show("UTF-8 bytes", list(sample.encode("utf-8")))
    show("'café' bytes", list("café".encode()))

    step(2, "Train byte-level BPE from scratch on the field guide")
    bpe = ByteBPE()
    learned = bpe.train(corpus, num_merges=300)
    show("corpus size", f"{len(corpus.encode('utf-8')):,} bytes")
    show("first 8 merges", [token for token, _ in learned[:8]])
    show("later merges", [token for token, _ in learned[290:298]])
    ids = bpe.encode(corpus)
    show(
        "tokens after 300 merges",
        f"{len(ids):,} ({len(corpus.encode('utf-8')) / len(ids):.2f} bytes per token)",
    )

    step(3, "Encode new text, and decode it back")
    for text in [
        "Pitch your tent before the trip.",
        "Zipper split on my sleeping bag",
        "Reißverschluss kaputt",
    ]:
        tokens = bpe.encode(text)
        pieces = [bpe.vocab[t].decode("utf-8", "replace") for t in tokens]
        show(f"{text!r}", f"{len(tokens)} tokens {pieces[:10]}")
        assert bpe.decode(tokens) == text
    print(
        "  Common words in the training text become one token; unfamiliar text falls back to bytes."
    )

    step(4, "Production tokenizers")
    enc = try_tiktoken()
    hf = try_hf_tokenizer()
    samples = {
        "English ticket": "My tent leaked through the seams in light rain on day 3 of my trip.",
        "Order IDs and numbers": "HP-207604, HP-826452, $19.99, 2026-10-03T14:20",
        "German": "Mein Zelt ist bei leichtem Regen an den Nähten undicht geworden.",
        "JSON": '{"ticket_id": "T-10042", "priority": "high", "tags": ["leak"]}',
    }
    rows = []
    for name, text in samples.items():
        row = [name, len(text), len(bpe.encode(text))]
        row.append(len(enc.encode(text)) if enc else "-")  # type: ignore[attr-defined]
        row.append(len(hf.encode(text).ids) if hf else "-")  # type: ignore[attr-defined]
        rows.append(row)
    table(["text", "chars", "our BPE (556)", "o200k_base", "gpt2"], rows)
    if enc:
        pieces = [enc.decode([t]) for t in enc.encode(samples["English ticket"])]  # type: ignore[attr-defined]
        show("o200k_base pieces", pieces)

    step(5, "Tokens are the unit of cost and of context")
    with (DATA_DIR / "support_tickets.csv").open(encoding="utf-8") as f:
        tickets = [f"{r['subject']}\n{r['body']}" for r in csv.DictReader(f)]
    count = (lambda t: len(enc.encode(t))) if enc else (lambda t: len(bpe.encode(t)))  # type: ignore[attr-defined]
    total = sum(count(t) for t in tickets)
    show("tokens in 500 tickets", f"{total:,} ({total / len(tickets):.0f} per ticket)")
    show(
        "cost to send them once",
        f"${total / 1e6 * PRICE_PER_MILLION_INPUT:.4f} at ${PRICE_PER_MILLION_INPUT}/1M tokens",
    )
    show(
        "tickets that fit in 128k",
        f"{128_000 // (total / len(tickets)):,.0f} (before instructions and answer)",
    )


if __name__ == "__main__":
    run_main(main)
