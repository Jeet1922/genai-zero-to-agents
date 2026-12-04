"""05.01: Generating embeddings: batching, normalization, memory, caching, and truncation.

Embeds every passage of the company document corpus with a local sentence-transformers model
(all-MiniLM-L6-v2, 384 dimensions). Measures how much batching speeds things up, checks that
the vectors are unit length, computes the memory a vector store needs, caches the matrix to
disk as a .npy file, shows why normalization matters for dot-product search, and demonstrates
that text beyond the model's maximum sequence length is silently cut off. Optionally compares
an Ollama embedding model.

Run it with:
    uv run python modules/05-embeddings-vector-search/01-generating-embeddings/main.py
"""

import hashlib
import re
import time
from collections.abc import Sequence
from pathlib import Path

import httpx

from common import SetupError, exit_missing, run_main
from common.config import get_settings
from common.docs import Passage, load_documents, split_passages
from common.llm import EmbeddingProvider, get_embedder
from common.utils import banner, show, step, table

try:
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "nlp")

BATCH_SIZE = 64
LONG_TEXT_WORDS = 300  # ~390 word-piece tokens: longer than all-MiniLM-L6-v2's 256-token limit
QUERY = "How long do I have to send back a jacket I never wore?"


def model_name(embedder: EmbeddingProvider) -> str:
    """The model identifier if the provider has one (e.g. 'sentence-transformers/...')."""
    return str(getattr(embedder, "model", embedder.name))


def embed_matrix(embedder: EmbeddingProvider, texts: Sequence[str]) -> np.ndarray:
    """Embed texts into an (n, d) float32 matrix. float32 is what vector stores use."""
    return np.asarray(embedder.embed(list(texts)), dtype=np.float32)


def cache_path(folder: Path, model: str, texts: Sequence[str]) -> Path:
    """File name = model name + hash of every text, in order.

    Change one character of one passage, or switch models, and the key changes, so a stale
    cache can never be served. The separator byte stops ["ab", "c"] and ["a", "bc"] colliding.
    """
    digest = hashlib.sha256(model.encode())
    for text in texts:
        digest.update(b"\x00")
        digest.update(text.encode())
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
    return folder / f"{safe_model}-{digest.hexdigest()[:16]}.npy"


def load_or_embed(
    embedder: EmbeddingProvider, texts: Sequence[str], folder: Path
) -> tuple[np.ndarray, bool]:
    """Return (vectors, was_cached). Embeds and saves to `folder` on a cache miss."""
    path = cache_path(folder, model_name(embedder), texts)
    if path.exists():
        return np.load(path), True
    vectors = embed_matrix(embedder, texts)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors, False


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1 (rows of all zeros are left as zeros)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def long_text(passages: Sequence[Passage], start: int, min_words: int) -> str:
    """Join consecutive passages from `start` until the text has at least `min_words` words."""
    parts: list[str] = []
    for passage in passages[start:]:
        parts.append(passage.text)
        if len(" ".join(parts).split()) >= min_words:
            break
    return " ".join(parts)


def mib(n_bytes: float) -> str:
    return f"{n_bytes / 2**20:,.1f} MiB"


def main(embedder: EmbeddingProvider | None = None, cache_dir: Path | None = None) -> None:
    banner("05.01 Generating embeddings")

    step(1, "Load the company passages and the embedding model")
    passages = split_passages(load_documents())
    texts = [p.text for p in passages]
    embedder = embedder or get_embedder("sentence-transformers")
    show("documents", len({p.doc for p in passages}))
    show("passages", len(passages))
    show("model", model_name(embedder))

    step(2, "Embed every passage")
    start = time.perf_counter()
    vectors = embed_matrix(embedder, texts)
    elapsed = time.perf_counter() - start
    n, d = vectors.shape
    show("matrix shape (n, d)", f"({n}, {d})")
    show("dimension reported by model", embedder.dimension)
    show("time for all passages", f"{elapsed * 1000:.0f} ms ({n / elapsed:,.0f} passages/s)")
    show("first 6 numbers of vector #0", np.round(vectors[0, :6], 3).tolist())

    step(3, f"Batching: 1 text per call vs {BATCH_SIZE} texts per call")
    # A model call has fixed overhead (tokenize, move tensors, run the network once). Sending
    # texts one at a time pays that overhead per text; a batch pays it once and lets the
    # matrix multiplications inside the network process many rows together.
    sample = texts[:BATCH_SIZE]
    start = time.perf_counter()
    for text in sample:
        embedder.embed([text])
    one_by_one = time.perf_counter() - start
    start = time.perf_counter()
    embedder.embed(sample)
    batched = time.perf_counter() - start
    table(
        ["strategy", "calls", "total ms", "ms per text"],
        [
            [
                "batch of 1",
                len(sample),
                f"{one_by_one * 1000:.1f}",
                f"{one_by_one * 1000 / len(sample):.2f}",
            ],
            [
                f"batch of {len(sample)}",
                1,
                f"{batched * 1000:.1f}",
                f"{batched * 1000 / len(sample):.2f}",
            ],
        ],
    )
    show("speedup from batching", f"{one_by_one / max(batched, 1e-9):.1f}x")

    step(4, "Are the vectors unit length?")
    # The course embedder asks for normalize_embeddings=True, so every vector has length 1.
    # Then dot product == cosine similarity, and search is one matrix multiplication.
    norms = np.linalg.norm(vectors, axis=1)
    show("norm min / mean / max", f"{norms.min():.4f} / {norms.mean():.4f} / {norms.max():.4f}")
    show("all within 1e-3 of 1.0", bool(np.allclose(norms, 1.0, atol=1e-3)))

    step(5, "Why normalization matters")
    encoder = getattr(embedder, "_encoder", None)
    if encoder is not None:
        # Ask the underlying model for raw (unnormalized) vectors to see their real lengths.
        raw = np.asarray(encoder.encode(texts[:BATCH_SIZE], normalize_embeddings=False))
        raw_norms = np.linalg.norm(raw, axis=1)
        show("raw norms, min / max", f"{raw_norms.min():.3f} / {raw_norms.max():.3f}")
    # Some embedding APIs return unnormalized vectors whose length grows with the text. Simulate
    # that by scaling each unit vector by its passage's word count, then rank by raw dot product.
    # Cosine ignores length; the raw dot product rewards long passages regardless of topic.
    words = np.array([len(t.split()) for t in texts], dtype=np.float32)
    unnormalized = vectors * words[:, None]
    query = normalize(embed_matrix(embedder, [QUERY]))[0]
    by_cosine = np.argsort(-(normalize(unnormalized) @ query))[:3]
    by_dot = np.argsort(-(unnormalized @ query))[:3]
    show("query", QUERY)
    table(
        ["rank", "cosine (normalized)", "words", "raw dot product", "words"],
        [
            [
                r + 1,
                f"{passages[c].doc} | {passages[c].section}"[:40],
                int(words[c]),
                f"{passages[o].doc} | {passages[o].section}"[:40],
                int(words[o]),
            ]
            for r, (c, o) in enumerate(zip(by_cosine, by_dot, strict=True))
        ],
    )
    show(
        "mean words, top-3 cosine / dot",
        f"{words[by_cosine].mean():.0f} / {words[by_dot].mean():.0f}",
    )

    step(6, "Memory: n x d x 4 bytes (float32)")
    table(
        ["corpus", "vectors", "float32", "float16", "int8"],
        [
            [label, f"{count:,}", mib(count * d * 4), mib(count * d * 2), mib(count * d)]
            for label, count in [
                ("this corpus", n),
                ("a help center", 100_000),
                ("a large product catalog", 10_000_000),
            ]
        ],
    )
    show("this matrix in memory", f"{vectors.nbytes:,} bytes = {n} x {d} x 4")

    step(7, "Cache embeddings to disk")
    # Embedding the same corpus twice is wasted compute (or money, with a hosted API).
    # The cache key covers everything that changes the output: the model and the exact texts.
    folder = cache_dir or get_settings().cache_dir / "embeddings"
    for attempt in (1, 2):
        start = time.perf_counter()
        cached, hit = load_or_embed(embedder, texts, folder)
        show(
            f"call {attempt}",
            f"{'HIT ' if hit else 'MISS'} {(time.perf_counter() - start) * 1000:.1f} ms  shape {cached.shape}",
        )
    show("cache file", cache_path(folder, model_name(embedder), texts).name)
    show("cached == fresh", bool(np.allclose(cached, vectors, atol=1e-5)))

    step(8, "Maximum sequence length: the tail is silently cut off")
    # Transformer encoders have a fixed maximum input length. all-MiniLM-L6-v2 keeps the first
    # 256 tokens and drops the rest without any warning. So the vector of a long text describes
    # only its beginning: whatever comes after the cut cannot be found by search.
    max_tokens = getattr(encoder, "max_seq_length", None)
    show("max_seq_length (tokens)", max_tokens or "none (this embedder has no limit)")
    head = long_text(passages, 0, LONG_TEXT_WORDS)
    tail = long_text(passages, len(passages) // 2, LONG_TEXT_WORDS)
    tokenizer = getattr(encoder, "tokenizer", None)
    if tokenizer is not None:
        show("tokens in the head text", len(tokenizer.encode(head)))
    show("words: head / tail", f"{len(head.split())} / {len(tail.split())}")
    e_head, e_head_tail, e_tail_head = embed_matrix(
        embedder, [head, f"{head} {tail}", f"{tail} {head}"]
    )
    table(
        ["text compared with the head", "cosine"],
        [
            [
                f"head + {len(tail.split())} other words appended",
                f"{float(e_head @ e_head_tail):.4f}",
            ],
            [f"{len(tail.split())} other words + head", f"{float(e_head @ e_tail_head):.4f}"],
        ],
    )
    print("  ~1.0 means the appended words never reached the model. Chunk long documents (06.02).")

    step(9, "Optional: an Ollama embedding model")
    settings = get_settings()
    if settings.provider != "ollama":
        show("skipped", f"GENAI_PROVIDER is '{settings.provider}', not 'ollama'")
        return
    errors: tuple[type[Exception], ...] = (SetupError, httpx.HTTPError, ConnectionError)
    try:
        import ollama

        errors = (*errors, ollama.ResponseError)
    except ImportError:
        pass
    try:
        ollama_embedder = get_embedder("ollama")
        start = time.perf_counter()
        ollama_vectors = embed_matrix(ollama_embedder, texts[:BATCH_SIZE])
        elapsed = time.perf_counter() - start
    except errors as err:
        show("skipped", f"Ollama embeddings unavailable: {str(err)[:80]}")
        return
    ollama_norms = np.linalg.norm(ollama_vectors, axis=1)
    show("model", model_name(ollama_embedder))
    show("dimension", ollama_vectors.shape[1])
    show(f"time for {len(ollama_vectors)} passages", f"{elapsed * 1000:.0f} ms")
    show("norm min / max", f"{ollama_norms.min():.3f} / {ollama_norms.max():.3f}")
    print("  Vectors from different models live in different spaces: never mix them in one index.")


if __name__ == "__main__":
    run_main(main)
