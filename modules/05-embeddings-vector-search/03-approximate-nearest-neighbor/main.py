"""05.03: Approximate nearest neighbor (ANN) search with FAISS: HNSW and IVF versus exact search.

Generates 20,000 clustered 384-dimensional vectors (the size of all-MiniLM-L6-v2 embeddings)
and compares an exact index (IndexFlatIP) with two approximate ones: HNSW (a layered
navigable graph) and IVF (k-means buckets). For each it measures build time, time per query,
recall@10 against the exact answer, and index size. It then checks that HNSW returns the same
top 5 passages as brute force on the real company documents, and builds a tiny navigable graph
search from scratch in NumPy to show the idea HNSW is built on.

Run it with:
    uv run python modules/05-embeddings-vector-search/03-approximate-nearest-neighbor/main.py
"""

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from common import exit_missing, run_main
from common.docs import load_documents, load_golden_qa, split_passages
from common.llm import EmbeddingProvider, get_embedder
from common.utils import banner, show, step, table

try:
    import faiss
    import numpy as np
except ImportError as exc:
    exit_missing(exc, "vector")

DIM = 384
N_CENTERS = 200
NOISE = 0.75  # length of the noise added to each unit-length cluster center
K = 10
HNSW_M = (16, 32)
HNSW_EF_SEARCH = (16, 64, 128)
IVF_NPROBE = (1, 8, 32)
GRAPH_DIM = 8
GRAPH_K = 10
LONG_LINKS = 4


@dataclass
class Result:
    index: str
    params: str
    build_s: float
    ms_per_query: float
    recall: float
    mib: float


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Unit-length float32 rows in one C-contiguous block: the layout FAISS requires."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / np.where(norms == 0, 1, norms), dtype=np.float32)


def make_dataset(
    n_vectors: int, n_queries: int, d: int = DIM, n_centers: int = N_CENTERS, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Clustered unit vectors, like real embeddings: documents about the same topic sit close
    together. Uniform random vectors would be unrealistically hard (every point roughly
    equidistant from every other) and would make every index look bad."""
    rng = np.random.default_rng(seed)
    centers = normalize(rng.standard_normal((n_centers, d)))

    def sample(count: int) -> np.ndarray:
        labels = rng.integers(0, n_centers, count)
        noise = rng.standard_normal((count, d)) * (NOISE / np.sqrt(d))
        return normalize(centers[labels] + noise)

    return sample(n_vectors), sample(n_queries)


def recall_at_k(approx_ids: np.ndarray, exact_ids: np.ndarray, k: int = K) -> float:
    """Average over queries of |approx top k ∩ exact top k| / k. FAISS pads missing results
    with -1, which never matches a real id."""
    overlaps = [
        len(set(a[:k].tolist()) & set(e[:k].tolist())) / k
        for a, e in zip(approx_ids, exact_ids, strict=True)
    ]
    return float(np.mean(overlaps)) if overlaps else 0.0


@contextmanager
def single_thread() -> Iterator[None]:
    """Time searches on one thread so ms/query means latency for one user, not batch throughput."""
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(previous)


def timed_search(index: faiss.Index, queries: np.ndarray, k: int = K) -> tuple[np.ndarray, float]:
    """Return (ids of shape (n_queries, k), milliseconds per query)."""
    with single_thread():
        start = time.perf_counter()
        _, ids = index.search(queries, k)  # returns (scores, ids)
        elapsed = time.perf_counter() - start
    return ids, elapsed * 1000 / len(queries)


def index_mib(index: faiss.Index) -> float:
    """Actual index size: serialize it and count the bytes.

    Rough formulas: flat = n·d·4 bytes; HNSW adds ~2·M neighbor ids (4 bytes each) per vector
    on the bottom layer; IVF adds an 8-byte id per vector plus nlist·d·4 bytes of centroids.
    """
    return len(faiss.serialize_index(index)) / 2**20


def build_knn_graph(vectors: np.ndarray, k: int) -> np.ndarray:
    """(n, k) array: row i lists the k nearest other points to point i, closest first.

    Brute force, O(n²·d): fine for 2,000 points, which is exactly why real systems build the
    graph incrementally instead (HNSW inserts each point by searching the graph built so far).
    """
    k = min(k, len(vectors) - 1)
    squared = (vectors**2).sum(axis=1)
    # |a - b|² = |a|² + |b|² - 2·a·b, for all pairs at once
    dist = squared[:, None] + squared[None, :] - 2 * vectors @ vectors.T
    np.fill_diagonal(dist, np.inf)  # a point is not its own neighbor
    nearest = np.argpartition(dist, k - 1, axis=1)[:, :k]
    order = np.argsort(np.take_along_axis(dist, nearest, axis=1), axis=1)
    return np.take_along_axis(nearest, order, axis=1)


def greedy_search(
    graph: np.ndarray | Sequence[Sequence[int]],
    vectors: np.ndarray,
    query: np.ndarray,
    start: int,
    max_steps: int = 100,
) -> tuple[int, int]:
    """Walk the graph toward the query. Returns (best node found, distance computations).

    At each node, measure the distance from the query to every neighbor and move to the
    closest one if it beats the current node. Stop when no neighbor is closer (a local
    minimum) or after max_steps expansions. Each step looks at ~k points instead of all n.
    """
    current = start
    current_dist = float(((vectors[current] - query) ** 2).sum())
    computations = 1
    for _ in range(max_steps):
        neighbors = np.asarray(graph[current], dtype=np.intp)
        if len(neighbors) == 0:
            break
        dists = ((vectors[neighbors] - query) ** 2).sum(axis=1)
        computations += len(neighbors)
        best = int(np.argmin(dists))
        if dists[best] >= current_dist:
            break  # no neighbor is closer: stop here
        current, current_dist = int(neighbors[best]), float(dists[best])
    return current, computations


def benchmark(base: np.ndarray, queries: np.ndarray) -> list[Result]:
    n, d = base.shape
    results = []

    # Exact: compares the query with every vector. The ground truth for recall.
    start = time.perf_counter()
    flat = faiss.IndexFlatIP(d)  # inner product == cosine on unit vectors
    flat.add(base)
    build = time.perf_counter() - start
    exact_ids, ms = timed_search(flat, queries)
    results.append(Result("Flat (exact)", "-", build, ms, 1.0, index_mib(flat)))

    # HNSW: a graph where each vector links to ~M neighbors, plus sparser "express" layers
    # on top. Search enters at the top layer and walks greedily downward, keeping a list of
    # the efSearch best candidates seen so far. Bigger efSearch = more recall, more time.
    for m in HNSW_M:
        start = time.perf_counter()
        hnsw = faiss.IndexHNSWFlat(d, m, faiss.METRIC_INNER_PRODUCT)
        hnsw.add(base)  # no training step: the graph is built by inserting points one by one
        build = time.perf_counter() - start
        for ef in HNSW_EF_SEARCH:
            hnsw.hnsw.efSearch = ef
            ids, ms = timed_search(hnsw, queries)
            results.append(
                Result(
                    "HNSW",
                    f"M={m} efSearch={ef}",
                    build,
                    ms,
                    recall_at_k(ids, exact_ids),
                    index_mib(hnsw),
                )
            )

    # IVF: k-means splits the vectors into nlist buckets ("Voronoi cells"). A query is
    # compared with the nlist centroids, then only with the vectors in the nprobe closest
    # buckets. nprobe=1 is fastest but misses neighbors that sit just across a bucket border.
    nlist = max(1, min(100, n // 39))  # FAISS wants >= 39 training points per centroid
    start = time.perf_counter()
    quantizer = faiss.IndexFlatIP(d)  # holds the centroids; must stay alive with the index
    ivf = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(base)  # runs k-means to find the bucket centroids
    ivf.add(base)
    build = time.perf_counter() - start
    for nprobe in IVF_NPROBE:
        ivf.nprobe = min(nprobe, nlist)
        ids, ms = timed_search(ivf, queries)
        results.append(
            Result(
                "IVFFlat",
                f"nlist={nlist} nprobe={ivf.nprobe}",
                build,
                ms,
                recall_at_k(ids, exact_ids),
                index_mib(ivf),
            )
        )
    return results


def main(
    n_vectors: int = 20_000,
    n_queries: int = 200,
    graph_points: int = 2_000,
    embedder: EmbeddingProvider | None = None,
) -> None:
    banner("05.03 Approximate nearest neighbor search")

    step(1, "A synthetic corpus with clustered structure")
    start = time.perf_counter()
    base, queries = make_dataset(n_vectors, n_queries)
    show("vectors / queries", f"{len(base):,} / {len(queries):,}")
    show("dimension", base.shape[1])
    show("clusters / noise", f"{N_CENTERS} / {NOISE}")
    show("dtype / C-contiguous", f"{base.dtype} / {base.flags['C_CONTIGUOUS']}")
    show("generated in", f"{(time.perf_counter() - start) * 1000:.0f} ms")

    step(2, f"Exact vs HNSW vs IVF: build time, latency, recall@{K}, size")
    results = benchmark(base, queries)
    table(
        ["index", "parameters", "build s", "ms/query", f"recall@{K}", "MiB"],
        [
            [
                r.index,
                r.params,
                f"{r.build_s:.2f}",
                f"{r.ms_per_query:.3f}",
                f"{r.recall:.3f}",
                f"{r.mib:.1f}",
            ]
            for r in results
        ],
    )
    print("  ms/query is single-threaded. Recall is measured against the exact index.")
    print("  ANN trades a little recall for speed; the gap grows with the number of vectors.")

    step(3, "HNSW on the real passages agrees with brute force")
    passages = split_passages(load_documents())
    embedder = embedder or get_embedder("sentence-transformers")
    matrix = normalize(np.asarray(embedder.embed([p.text for p in passages])))
    hnsw = faiss.IndexHNSWFlat(matrix.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.add(matrix)
    hnsw.hnsw.efSearch = 64
    golden = [q for q in load_golden_qa() if q.type != "unanswerable"]
    picks = [golden[0], golden[len(golden) // 2], golden[-1]]
    q_vectors = normalize(np.asarray(embedder.embed([q.question for q in picks])))
    _, hnsw_ids = hnsw.search(q_vectors, 5)
    rows = []
    for qa, q, approx in zip(picks, q_vectors, hnsw_ids, strict=True):
        exact = np.argsort(-(matrix @ q))[:5]
        same = set(exact.tolist()) == set(approx.tolist())
        rows.append(
            [
                qa.question[:48],
                passages[int(exact[0])].doc,
                passages[int(approx[0])].doc,
                "yes" if same else "no",
            ]
        )
    table(["question", "brute-force top-1", "HNSW top-1", "same top-5"], rows)
    show("passages indexed", hnsw.ntotal)

    step(4, "From scratch: greedy search on a navigable graph")
    # The core idea of HNSW: link each point to its nearest neighbors, then answer a query
    # by walking the graph, always stepping to the neighbor closest to the query.
    rng = np.random.default_rng(0)
    points = normalize(rng.standard_normal((graph_points, GRAPH_DIM)))
    graph_queries = normalize(rng.standard_normal((100, GRAPH_DIM)))
    true_nearest = np.argmin(
        ((graph_queries[:, None, :] - points[None, :, :]) ** 2).sum(axis=2), axis=1
    )
    start = time.perf_counter()
    knn = build_knn_graph(points, GRAPH_K)
    show(f"kNN graph build (k={GRAPH_K})", f"{(time.perf_counter() - start) * 1000:.0f} ms")
    # Pure nearest-neighbor links only make short hops, and the walk can get stuck in a
    # local minimum. A few random long-range links act like highways (a "small world" graph);
    # HNSW gets the same effect from its sparse upper layers.
    with_long_links = np.hstack([knn, rng.integers(0, graph_points, (graph_points, LONG_LINKS))])
    rows = [["brute force", "1.000", f"{graph_points:,}"]]
    for label, graph in [
        (f"greedy, kNN graph (k={GRAPH_K})", knn),
        (f"greedy, kNN + {LONG_LINKS} random links", with_long_links),
    ]:
        found, costs = [], []
        for q in graph_queries:
            best, computations = greedy_search(
                graph, points, q, int(rng.integers(graph_points)), graph_points
            )
            found.append(best)
            costs.append(computations)
        hit_rate = float(np.mean(np.array(found) == true_nearest))
        rows.append([label, f"{hit_rate:.3f}", f"{np.mean(costs):,.0f}"])
    table(["method", "recall@1", "distance computations / query"], rows)
    print("  HNSW keeps efSearch candidates instead of one and starts from a top layer,")
    print("  which is how it keeps recall high in 384 dimensions while touching few points.")


if __name__ == "__main__":
    run_main(main)
