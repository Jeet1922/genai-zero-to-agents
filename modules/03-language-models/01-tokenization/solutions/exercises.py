"""Reference solutions for 03.01."""

import itertools
from collections import Counter


def most_common_pair(ids: list[int]) -> tuple[int, int] | None:
    if len(ids) < 2:
        return None
    counts = Counter(itertools.pairwise(ids))
    best = max(counts.values())
    # Counter preserves first-seen order, so the first pair with the best count appeared first.
    return next(pair for pair, n in counts.items() if n == best)


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text: str, num_merges: int) -> dict[tuple[int, int], int]:
    ids = list(text.encode("utf-8"))
    merges: dict[tuple[int, int], int] = {}
    for k in range(num_merges):
        pair = most_common_pair(ids)
        if pair is None or Counter(itertools.pairwise(ids))[pair] < 2:
            break
        merges[pair] = 256 + k
        ids = _merge(ids, pair, 256 + k)
    return merges


def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        candidates = [p for p in itertools.pairwise(ids) if p in merges]
        if not candidates:
            break
        pair = min(candidates, key=lambda p: merges[p])
        ids = _merge(ids, pair, merges[pair])
    return ids


def decode(ids: list[int], merges: dict[tuple[int, int], int]) -> str:
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8")
