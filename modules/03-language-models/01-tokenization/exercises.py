"""03.01 exercises: build BPE yourself. Run the checks with:

uv run pytest modules/03-language-models/01-tokenization --target=exercises
"""


# Exercise 1 (easy)
def most_common_pair(ids: list[int]) -> tuple[int, int] | None:
    """The most frequent adjacent pair in ids; ties go to the pair that appears FIRST.
    Return None if there are fewer than two ids.
    most_common_pair([1, 2, 3, 1, 2]) == (1, 2)
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def train_bpe(text: str, num_merges: int) -> dict[tuple[int, int], int]:
    """Byte-level BPE training: ids = list(text.encode("utf-8")), then num_merges times
    merge the most common pair (use most_common_pair) into a new id 256, 257, ...
    Stop early if no pair occurs at least twice. Return the merges {pair: new_id}
    (a dict keeps insertion order, which is the order merges were learned).
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    """Encode text with learned merges: start from UTF-8 bytes and repeatedly apply the
    applicable merge that was learned EARLIEST (lowest new id), until none applies.
    Also write decode(ids, merges) below so that decode(encode(t, m), m) == t for any t.
    """
    raise NotImplementedError("TODO: exercise 3")


def decode(ids: list[int], merges: dict[tuple[int, int], int]) -> str:
    """Inverse of encode. Hint: rebuild each id's bytes from the merges in learned order."""
    raise NotImplementedError("TODO: exercise 3")
