# 05.03 — Approximate Nearest Neighbor Search
> Prerequisites: [05.02](../02-brute-force-search/README.md) | Time: 1.5 h | Requires: local
> Library versions: faiss-cpu 1.16.0, numpy 2.5.5, sentence-transformers 6.3.0

## Learning Objectives

You will be able to:

1. Explain why exact search stops scaling, and what an approximate nearest neighbor (ANN) index gives up in exchange for speed.
2. Trace an IVF search by hand: k-means centroids, `nlist` buckets, and `nprobe` buckets searched per query.
3. Explain HNSW from the from-scratch greedy graph search: navigable graphs, greedy routing, local minima, layers, and the parameters M, efConstruction, and efSearch.
4. Read a benchmark of recall@10, latency, build time, and memory, and choose index parameters from it.
5. Decide when brute force is still the right answer.

## Connecting to What You Know

05.02's brute-force search is a full table scan. An ANN index is the vector equivalent of a
database index: a structure built ahead of time so that a query touches a small fraction of the
rows. The difference from a B-tree is the contract. A B-tree index returns exactly the rows a
scan would return. An ANN index usually returns the same top results, and sometimes misses one,
like a cache that occasionally serves a slightly different answer in exchange for being 25x
faster. You choose how often it may miss by setting its parameters, the same way you tune a
cache's size and expiry against its hit rate.

## The Big Idea (Plain English)

Imagine finding the house closest to a given address in a country with no street map, only
houses. Brute force means visiting every house. Two shortcuts are much faster.

The first is postal districts. Before anyone asks, divide the country into districts and note
each district's center. To answer a question, find the district whose center is nearest to the
address and search only the houses inside it. If the address is near a district border, the
closest house might be just across it, so you may also check the next two or three nearest
districts. That is **IVF**: districts are clusters, and "how many districts to check" is a dial
between speed and accuracy.

The second is asking for directions. Every house knows a handful of its neighbors. Start at any
house, ask "which of your neighbors is closer to the address?", walk there, and repeat until no
neighbor is closer. On local streets alone this is slow and can dead-end in a cul-de-sac that is
close but not closest. So add highways: a few houses also know distant houses, and there is a
top-level map with only big cities on it. You start on the highway, get to the right region in a
few hops, then take local streets. Keeping several promising routes in mind at once, instead of
one, avoids most dead ends. That is **HNSW**.

Where the analogy breaks down: the "country" has 384 dimensions, not 2, and in high dimensions
almost every point is far from almost every other, so districts and neighborhoods are much less
tidy than on a map. And "closest" means the highest cosine similarity, not walking distance.

## Where You've Seen This

Every vector database (05.04), and the vector search features of general-purpose databases,
uses an ANN index once a collection grows past a size where scanning is fast enough. pgvector
offers IVF and HNSW indexes; many hosted vector databases use HNSW or a graph index of the same
family by default. Large recommendation and image-search systems serve billions of vectors with
IVF combined with compression. FAISS, used in this lesson, is the library many of those systems
are built on or benchmarked against.

## How It Actually Works

### The problem: exact search is linear

05.02 measured one exact query on 50,000 384-d vectors at 2.8 ms on one CPU. The cost is
O(n·d): at that rate, one million vectors take about 56 ms and ten million about half a second
per query, before any concurrency. A search box serving 50 queries a second on ten million
vectors would need about 28 CPU cores just for the scans (50 × 0.56 s). Nothing about that is wrong; it just
does not scale.

The way out is to stop comparing the query with every vector. Any method that skips vectors can
miss the true nearest one, so the result becomes **approximate**. **Approximate nearest neighbor
(ANN) search** returns vectors that are very likely, but not guaranteed, to be the true top k.
The quality of an ANN index is measured as recall against exact search:

recall@k = (1 / Q) × Σ over queries of |A_k ∩ E_k| / k

- Q is the number of queries.
- E_k is the set of the k ids returned by exact search for that query; A_k is the set returned by the ANN index.
- |A_k ∩ E_k| / k is the share of the true top k that the index found. 1.000 means it found all of them for every query.

This is the fraction form from 05.02, with the exact results playing the role of the relevant
set. It measures how well the index approximates exact search, not whether the results answer
the question. Exact search's mistakes are inherited.

### Intuition, built step by step

**Step 1: data is not uniform.** Real embeddings form clumps: passages about returns sit near
each other, far from passages about incident response. A query's neighbors are almost always in
the same clump as the query.

**Step 2: skip clumps that cannot matter.** If you know which clump a query falls in, you can
search only that clump (IVF).

**Step 3: or walk toward the answer.** If every vector knows its near neighbors, you can start
anywhere and walk downhill toward the query, touching only the vectors along the path (graphs,
HNSW).

**Step 4: pay with recall.** Both shortcuts can miss a neighbor that sits across a clump border
or off the walked path. Parameters control how much extra work is done to reduce misses.

The three families you will meet:

- **Clustering / inverted file (IVF)**: partition vectors into buckets with k-means, search the nearest few buckets.
- **Graph (HNSW and relatives)**: link each vector to neighbors, search by walking the graph.
- **Quantization (PQ)**: compress each vector so that more fit in memory and each comparison is cheaper. Usually combined with IVF. Mentioned here only.

### IVF: precise definition

**Build (training).** Run **k-means** on the vectors: choose `nlist` **centroids** (cluster
centers) so that each vector is close to its nearest centroid. k-means alternates two steps until
nothing changes: assign every vector to its nearest centroid, then move each centroid to the
mean of the vectors assigned to it. Then store each vector in the list (**inverted list**, the
same name as in a search engine's term index) of its nearest centroid. Each list's region of
space is called a **Voronoi cell**: all points closer to that centroid than to any other.

**Search.** For a query q:

1. Compare q with all `nlist` centroids.
2. Pick the `nprobe` nearest centroids.
3. Compare q with every vector in those `nprobe` lists, exactly, and return the top k.

**Cost.** About nlist + nprobe × (n / nlist) comparisons per query, if lists are equally sized.

- n is the number of vectors; n / nlist is the average list size.
- nlist is the number of centroids; larger means smaller lists but more centroids to compare.
- nprobe is how many lists to scan; larger means better recall and more work. nprobe = nlist is exact search plus overhead.

For a fixed nprobe, the cost is smallest when nlist ≈ √(nprobe × n), because that balances the
two terms. For n = 20,000 and nprobe = 1 that is √20,000 ≈ 141. `main.py` uses 100, also
because FAISS wants at least 39 training points per centroid.

```mermaid
flowchart TB
    Q["query q"] --> C["compare with nlist = 100 centroids"]
    C --> P["keep the nprobe nearest"]
    P --> L1["list 17: ~200 vectors"]
    P --> L2["list 42: ~200 vectors<br/>(only if nprobe >= 2)"]
    L1 --> S["exact scores on scanned vectors only"]
    L2 --> S
    S --> K["top k"]
```

*What to notice:* with nprobe = 1 the query is compared with 100 centroids and about 200
vectors, 300 comparisons instead of 20,000.

### IVF worked example by hand (2-D)

Eight points, nlist = 2. After k-means, the clusters are:

| cell | points | centroid (mean) |
|---|---|---|
| 1 | (1, 1), (2, 1), (1, 2), (4, 4) | ((1+2+1+4)/4, (1+1+2+4)/4) = (2, 2) |
| 2 | (8, 8), (9, 8), (8, 9), (5, 5) | ((8+9+8+5)/4, (8+8+9+5)/4) = (7.5, 7.5) |

Check two border points with squared distances. (4, 4) to (2, 2): 2² + 2² = 8; to (7.5, 7.5):
3.5² + 3.5² = 24.5, so it belongs to cell 1. (5, 5) to (2, 2): 3² + 3² = 18; to (7.5, 7.5):
2.5² + 2.5² = 12.5, so cell 2. The assignment is stable.

Query q = (4.6, 4.6).

1. **Centroids:** to (2, 2): 2.6² + 2.6² = 13.52. To (7.5, 7.5): 2.9² + 2.9² = 16.82. Cell 1 is nearer.
2. **nprobe = 1:** scan cell 1. Squared distances: (4, 4) gives 0.6² + 0.6² = 0.72; the others are farther. Answer: (4, 4). Cost: 2 centroids + 4 points = 6 comparisons.
3. **True nearest:** (5, 5) at 0.4² + 0.4² = 0.32, which sits in cell 2. nprobe = 1 **missed it**, because the query is near the cell border.
4. **nprobe = 2:** scan both cells and find (5, 5). Cost: 2 + 8 = 10 comparisons, more than brute force's 8.

Two lessons in eight points: border queries are where IVF loses recall, and on tiny data an index
costs more than it saves.

### Graphs: greedy search from scratch

Step 4 of `main.py` builds the idea HNSW rests on. It takes 2,000 random unit vectors in 8
dimensions and builds a **k-nearest-neighbor graph** (**kNN graph**): each point stores the ids
of its k = 10 nearest other points. Then `greedy_search()` answers a query:

1. Start at a random node. Compute its distance to the query.
2. Compute the distance from the query to each neighbor of the current node.
3. If the best neighbor is closer than the current node, move there and repeat step 2.
4. Otherwise stop. The current node is a **local minimum**: no neighbor is closer, though some distant node might be.

**Worked example by hand.** Five nodes in 2-D, edges as listed, query Q = (4, 3.5):

| node | position | neighbors | squared distance to Q |
|---|---|---|---|
| S | (0, 0) | A, B | 4² + 3.5² = 28.25 |
| A | (2, 0) | S, C | 2² + 3.5² = 16.25 |
| B | (0, 2.5) | S, T | 4² + 1² = 17.00 |
| C | (5, 0) | A | 1² + 3.5² = 13.25 |
| T | (4, 4) | B | 0² + 0.5² = 0.25 |

Greedy from S: neighbors A (16.25) and B (17.00), so move to A. A's neighbors: S (28.25), C
(13.25), so move to C. C's only neighbor is A (16.25), which is not closer. Stop at C, distance
13.25. The true nearest is T, distance 0.25, reachable only through B, which greedy passed over
because B looked slightly worse than A at the first step.

The measured result, on 100 random queries:

| method | recall@1 | distance computations / query |
|---|---|---|
| brute force | 1.000 | 2,000 |
| greedy, kNN graph (k=10) | 0.450 | 55 |
| greedy, kNN + 4 random links | 0.580 | 69 |

Greedy search touched 55 points instead of 2,000, 36x fewer. With 10 neighbors per step that is
1 starting point plus about 5.4 expansions, the last of which finds no improvement. But it found
the true nearest neighbor for only 45 of 100 queries; the rest ended in local minima like C.

Adding 4 random long-range links per node raised recall@1 to 0.580 at 69 computations. Graphs
whose nodes have mostly local links plus a few long ones are called **small-world** graphs: any
node can reach any other in a few hops, the way any two people are linked through a short chain
of acquaintances. A graph where greedy routing reliably reaches the target is called
**navigable**. Random links helped only a little here because greedy search still follows one
path and stops at the first dead end. HNSW fixes that with two more ideas.

### HNSW: precise definition

**Hierarchical Navigable Small World (HNSW)** is a graph index with three ingredients.

**1. A beam instead of one path.** Search keeps a list of the `ef` best nodes found so far
(**efSearch** at query time). Repeatedly take the closest unexpanded candidate, compute distances
to its neighbors, and add any neighbor that beats the worst entry in the list, trimming the list
back to ef. Stop when the closest unexpanded candidate is farther than everything in the list.
Return the top k of the list (k ≤ ef).

In the 5-node example, with ef = 3: after expanding S the list is {A 16.25, B 17.00, S 28.25}.
Expanding A adds C (13.25): {C, A, B}. Expanding C adds nothing. B is still in the list, so it is
expanded too, and it adds T (0.25): {T, C, A}. The search returns T, the true nearest. With
ef = 2, B is pushed out of the list when C arrives and is never expanded, so the search stops at
C as greedy did. Larger ef explores more alternatives, which is exactly the recall-for-time dial.

**2. Layers like an express highway.** Every node is in the bottom layer, layer 0. When a node is
inserted it also gets a random top level: with M neighbors per node, a node reaches layer 1 or
higher with probability 1/M, layer 2 or higher with probability 1/M², and so on. For 20,000
vectors and M = 16, about 20,000 / 16 = 1,250 nodes reach layer 1, about 78 reach layer 2, and
about 5 reach layer 3. Upper layers are sparse, so their links span long distances. Search starts
at the single entry point on the top layer, walks greedily to the node closest to the query
there, drops down one layer starting from that node, and repeats. Only layer 0 is searched with
the full efSearch beam.

```mermaid
flowchart TB
    subgraph L2["layer 2: ~78 nodes, long links"]
        E["entry point"] --> X2["closest here"]
    end
    subgraph L1["layer 1: ~1,250 nodes"]
        X1a["start = closest from layer 2"] --> X1b["closest here"]
    end
    subgraph L0["layer 0: all 20,000 nodes, up to 2M links each"]
        X0a["start = closest from layer 1"] --> B["beam search with efSearch candidates"] --> R["top k"]
    end
    X2 --> X1a
    X1b --> X0a
```

*What to notice:* each upper layer only brings the search to the right neighborhood; the expensive
part, the beam of efSearch candidates, runs once, at the bottom.

**3. Built by inserting points one at a time.** There is no training step. To insert a vector,
HNSW searches the graph built so far for its nearest candidates (keeping **efConstruction** of
them; FAISS's default is 40), then links it to up to **M** of them on each of its layers (FAISS
allows 2M on layer 0). The links are chosen with a heuristic that prefers neighbors in different
directions over many neighbors bunched together on one side, which is what keeps the graph
navigable and avoids dead ends like C.

The parameters and their trade-offs:

| parameter | set when | raises | costs |
|---|---|---|---|
| M (links per node) | build | recall at a given efSearch, robustness | memory (about 2M × 4 bytes per vector on layer 0), build time, slightly slower queries |
| efConstruction | build | graph quality, hence recall | build time only |
| efSearch | query (can change per query) | recall | query latency |

The memory formula checks out against the run: M = 16 adds about 2 × 16 × 4 = 128 bytes per
vector, 2.4 MiB for 20,000 vectors; the measured index is 32.0 − 29.3 = 2.7 MiB larger than
flat, the rest being upper layers and bookkeeping. M = 32 predicts 4.9 MiB and measured 5.2 MiB.

```mermaid
sequenceDiagram
    participant App
    participant Q as Quantizer / entry layer
    participant B as Bottom layer or lists
    App->>Q: query vector
    Q-->>App: region: nprobe lists (IVF) or start node (HNSW)
    App->>B: exact scores inside that region only
    B-->>App: top k ids and scores (approximate)
```

*What to notice:* both families do a cheap coarse step to choose a region, then exact scoring on a
small subset; they differ in how the region is found.

### Reading the real results

Step 1 generates 20,000 database vectors and 200 queries in 384 dimensions, drawn around 200
random cluster centers with noise of length 0.75. Step 2 times each index on one thread:

| index | parameters | build s | ms/query | recall@10 | MiB |
|---|---|---|---|---|---|
| Flat (exact) | - | 0.01 | 0.578 | 1.000 | 29.3 |
| HNSW | M=16 efSearch=16 | 0.29 | 0.023 | 0.934 | 32.0 |
| HNSW | M=16 efSearch=64 | 0.29 | 0.058 | 1.000 | 32.0 |
| HNSW | M=16 efSearch=128 | 0.29 | 0.100 | 1.000 | 32.0 |
| HNSW | M=32 efSearch=16 | 0.39 | 0.027 | 0.984 | 34.5 |
| HNSW | M=32 efSearch=64 | 0.39 | 0.060 | 1.000 | 34.5 |
| HNSW | M=32 efSearch=128 | 0.39 | 0.120 | 1.000 | 34.5 |
| IVFFlat | nlist=100 nprobe=1 | 0.10 | 0.012 | 1.000 | 29.6 |
| IVFFlat | nlist=100 nprobe=8 | 0.10 | 0.055 | 1.000 | 29.6 |
| IVFFlat | nlist=100 nprobe=32 | 0.10 | 0.199 | 1.000 | 29.6 |

What the table shows:

- **HNSW, M = 16, efSearch = 16** is 25x faster than exact (0.578 / 0.023) and finds 93.4% of the true top 10. Raising efSearch to 64 reaches 1.000 at 10x faster than exact. Raising M to 32 lifts recall at efSearch = 16 from 0.934 to 0.984 for 2.5 MiB more memory and a 34% longer build (0.39 s against 0.29 s).
- **IVF cost follows the formula.** Predicted comparisons: nprobe = 1 gives 100 + 200 = 300; nprobe = 8 gives 100 + 1,600 = 1,700; nprobe = 32 gives 100 + 6,400 = 6,500. Against 20,000 for flat, that predicts speedups of 67x, 12x, and 3.1x. Measured: 48x, 10.5x, and 2.9x. The gap at nprobe = 1 is fixed per-query overhead.
- **IVF memory** is flat plus an 8-byte id per vector and the centroids: 20,000 × 8 + 100 × 384 × 4 = 313,600 bytes, 0.3 MiB, matching 29.6 − 29.3.

**Be honest about IVF nprobe = 1 hitting 1.000.** That result is a property of this synthetic
data, not of IVF. Each point is its cluster center plus noise of length 0.75, so a point's cosine
with its own center is about 1 / √(1 + 0.75²) = 0.8, two points in the same cluster have cosine
about 0.64, and points from different random centers in 384 dimensions have cosine near 0. Every
query's 10 nearest neighbors are in its own cluster of about 100 points, and k-means with 100
lists puts whole clusters into single lists. No neighbor ever sits across a border. Real
embeddings are less kind: in 05.02, related and unrelated passages scored in overlapping ranges
(answerable top-1 scores from 0.324 to 0.745), topics blend into each other, and many queries
land near cell borders like q = (4.6, 4.6) above. On real data, expect IVF to need nprobe of
several percent of nlist for high recall, and HNSW to need a larger efSearch than here. The
lesson's own comment says it: the gap grows with the number of vectors. Measure on your data.

**Step 3, real passages.** HNSW (M = 32, efSearch = 64) on the 332 company passages returned the
same top 5 as brute force for all three sample questions, including the same top-1 for the
jacket question: the care guide, which 05.02 showed is the wrong document. An ANN index can at
best match exact search; it cannot fix the embedding model's ranking.

### Recall, latency, memory: choosing

```mermaid
flowchart LR
    N{"how many vectors?"} -->|"under ~100k, or heavy filters"| F["Flat (exact)"]
    N -->|"100k to tens of millions, fits in RAM"| H["HNSW<br/>tune efSearch for recall"]
    N -->|"RAM is the limit, or fast rebuilds"| I["IVF (+ PQ)<br/>tune nprobe for recall"]
```

*What to notice:* the decision starts from size and memory, then recall targets set the query-time
parameter.

- **HNSW** gives the best recall per millisecond in most published benchmarks and needs no training, but uses extra memory for links, builds more slowly, and FAISS's HNSW index does not support removing vectors. Vector databases handle deletes by marking entries deleted and rebuilding periodically.
- **IVF** builds faster (0.10 s against 0.29 s here), adds little memory, and pairs with compression, but needs a training step on representative data, and its lists drift out of balance as data changes, so it needs periodic retraining.
- **Product quantization (PQ)**, briefly: split each 384-d vector into 48 pieces of 8 numbers, replace each piece by the id (1 byte) of the nearest of 256 learned piece-centroids, and store 48 bytes instead of 1,536, 32x less. Distances become approximate too, so systems re-score a shortlist with full vectors.

### When brute force is still the right answer

- **Small collections.** Up to roughly a hundred thousand vectors, one exact query is a few milliseconds or less (2.8 ms at 50,000 in 05.02). An index adds build time, memory, and recall loss for little gain.
- **Heavy metadata filters.** If a filter like "this customer's documents only" leaves a few thousand candidates, scanning them exactly is fast and avoids graph searches that find mostly filtered-out neighbors.
- **Exact results required.** Audits, deduplication, and evaluation ground truth need the true top k.
- **Batch or offline jobs.** Scoring many queries at once as one matrix product (05.02) uses hardware very efficiently, especially on a GPU.
- **Constantly changing data.** A NumPy matrix has no graph to repair.

### Why it is designed this way

- **Why not a tree, like a B-tree or k-d tree?** Tree indexes split space one dimension at a time. In 384 dimensions a query's neighbors end up spread over so many branches that the search visits most of the tree anyway. Clustering and graphs adapt to where the data actually is.
- **Why random levels in HNSW?** Assigning levels randomly, with probability shrinking by 1/M per layer, gives each layer about 1/M as many nodes as the one below without any global rebalancing, the same idea as a skip list.
- **Why a beam?** A single greedy path stops at the first local minimum (recall@1 0.450 in step 4). Keeping ef candidates lets the search back out of dead ends at a cost that grows smoothly with ef.

### Failure modes and limits

- **Recall loss you never measured.** Default parameters can silently return fewer true neighbors on your data than on a benchmark. Always compute recall@k against a Flat index on a sample of real queries.
- **Synthetic benchmarks that flatter.** Strongly clustered data, as in step 2, makes every index look perfect.
- **Memory blowup.** HNSW stores vectors plus links; at 10 million 384-d float32 vectors with M = 32, links add about 2.4 GiB on top of 14.3 GiB of vectors.
- **Stale IVF centroids.** Trained on last year's documents, the lists become unbalanced and recall drops. Retrain.
- **Filtered search.** Graph walks can fail when most neighbors are filtered out; vector databases add special handling (05.04).

### Check your understanding

1. An IVF index has n = 1,000,000 and nlist = 1,000. About how many comparisons does a query take with nprobe = 10, and how does that compare with brute force?

<details><summary>Answer</summary>

nlist + nprobe × n / nlist = 1,000 + 10 × 1,000 = 11,000 comparisons, against 1,000,000 for brute force: about 91x fewer.

</details>

2. In the 2-D IVF example, why did nprobe = 1 miss the true nearest point?

<details><summary>Answer</summary>

The query (4.6, 4.6) was nearer to cell 1's centroid (squared distance 13.52 against 16.82), but its true nearest point (5, 5) belongs to cell 2. Points near a cell border can have their nearest neighbor in another cell, and scanning only one cell cannot see it.

</details>

3. Why did greedy search on the kNN graph reach recall@1 of only 0.450, and what two HNSW features address that?

<details><summary>Answer</summary>

Greedy search follows a single path and stops at the first node with no closer neighbor, a local minimum, which is often not the global nearest. HNSW keeps a beam of efSearch candidates so it can explore alternatives, and starts from sparse upper layers whose long links bring it to the right region before the local search begins.

</details>

4. HNSW with M = 16 and efSearch = 16 scored recall@10 of 0.934. Name two changes that raise recall and what each costs.

<details><summary>Answer</summary>

Raise efSearch (to 64 it reached 1.000, at 0.058 ms instead of 0.023 ms per query), which costs only query time. Or raise M (to 32 it reached 0.984), which costs memory (2.5 MiB more here) and build time (0.39 s instead of 0.29 s).

</details>

5. IVF with nprobe = 1 had recall 1.000. Why should you not expect that on real embeddings?

<details><summary>Answer</summary>

The synthetic data was 200 tight, well-separated clusters, so every query's neighbors sat inside one IVF list. Real embedding clusters overlap and many queries fall near cell borders, so nprobe = 1 misses neighbors in adjacent cells.

</details>

## Code Walkthrough

- `make_dataset()` draws 200 random unit centers, adds Gaussian noise scaled to length 0.75, and normalizes, so vectors are clustered like (but more cleanly than) real embeddings. `normalize()` returns C-contiguous float32, the layout FAISS requires.
- `benchmark()` builds `IndexFlatIP` (exact; inner product equals cosine on unit vectors) as ground truth, then `IndexHNSWFlat(d, m, METRIC_INNER_PRODUCT)` for each M, setting `hnsw.hnsw.efSearch` before each timing, then `IndexIVFFlat` with a flat quantizer, `train()` (k-means), `add()`, and `nprobe`.
- `timed_search()` runs inside `single_thread()`, so ms/query is one user's latency, not multi-core throughput.
- `recall_at_k()` averages the overlap of approximate and exact id sets per query. `index_mib()` serializes each index to measure its real size.
- `build_knn_graph()` computes all pairwise squared distances with |a − b|² = |a|² + |b|² − 2a·b and keeps each row's k smallest. `greedy_search()` is the four-step walk described above.

## Run It

```bash
uv run python modules/05-embeddings-vector-search/03-approximate-nearest-neighbor/main.py
```

Output (captured in CI on a 4-core CPU; trimmed, your timings will differ):

```text
[Step 1] A synthetic corpus with clustered structure
------------------------------------------------------------------------
  vectors / queries            20,000 / 200
  dimension                    384
  clusters / noise             200 / 0.75
  dtype / C-contiguous         float32 / True
  generated in                 113 ms

[Step 2] Exact vs HNSW vs IVF: build time, latency, recall@10, size
------------------------------------------------------------------------
  index         parameters           build s  ms/query  recall@10  MiB
  ------------  -------------------  -------  --------  ---------  ----
  Flat (exact)  -                    0.01     0.578     1.000      29.3
  HNSW          M=16 efSearch=16     0.29     0.023     0.934      32.0
  HNSW          M=16 efSearch=64     0.29     0.058     1.000      32.0
  HNSW          M=16 efSearch=128    0.29     0.100     1.000      32.0
  HNSW          M=32 efSearch=16     0.39     0.027     0.984      34.5
  HNSW          M=32 efSearch=64     0.39     0.060     1.000      34.5
  HNSW          M=32 efSearch=128    0.39     0.120     1.000      34.5
  IVFFlat       nlist=100 nprobe=1   0.10     0.012     1.000      29.6
  IVFFlat       nlist=100 nprobe=8   0.10     0.055     1.000      29.6
  IVFFlat       nlist=100 nprobe=32  0.10     0.199     1.000      29.6
  ms/query is single-threaded. Recall is measured against the exact index.
  ANN trades a little recall for speed; the gap grows with the number of vectors.

[Step 3] HNSW on the real passages agrees with brute force
------------------------------------------------------------------------
  question                                          brute-force top-1                HNSW top-1                       same top-5
  ------------------------------------------------  -------------------------------  -------------------------------  ----------
  I bought a jacket online and never wore it, tags  care-guide-down-jacket.md        care-guide-down-jacket.md        yes
  We just closed a SEV2 outage. How long do we hav  it-incident-response-runbook.md  it-incident-response-runbook.md  yes
  Does the longer holiday return deadline apply to  holiday-returns-2026.md          holiday-returns-2026.md          yes
  passages indexed             332

[Step 4] From scratch: greedy search on a navigable graph
------------------------------------------------------------------------
  kNN graph build (k=10)       77 ms
  method                        recall@1  distance computations / query
  ----------------------------  --------  -----------------------------
  brute force                   1.000     2,000
  greedy, kNN graph (k=10)      0.450     55
  greedy, kNN + 4 random links  0.580     69
  HNSW keeps efSearch candidates instead of one and starts from a top layer,
  which is how it keeps recall high in 384 dimensions while touching few points.
```

## Experiment

1. Raise `NOISE` to 1.5 so clusters overlap. Which index loses recall first, and does IVF nprobe = 1 still reach 1.000?
2. Run `main(n_vectors=200_000)`. How do the Flat and HNSW ms/query change, and does the speedup grow?
3. Add `4` to `HNSW_EF_SEARCH` and find the smallest efSearch that keeps recall@10 above 0.95.
4. Change `LONG_LINKS` to 0, 16, and 64 in step 4. How do recall@1 and distance computations move?
5. Set `GRAPH_DIM` to 32. Does greedy search get better or worse in higher dimensions?

## Exercises

Open `exercises.py`.

1. **Easy:** `recall_at_k(approx_ids, exact_ids, k)` that ignores FAISS's `-1` padding.
2. **Medium:** `build_knn_graph(vectors, k)` by brute force, closest first, never including the point itself.
3. **Hard:** `greedy_search(graph, vectors, query, start, max_steps)` that returns the node it stops at and the number of distance computations.

```bash
uv run pytest modules/05-embeddings-vector-search/03-approximate-nearest-neighbor --target=exercises
```

## Common Pitfalls

- **Never measuring recall.** Keep a Flat index (or a NumPy scan) over a sample and compare top k on real queries after every parameter change.
- **Tuning on synthetic or random data.** Random uniform vectors make every index look bad; tight clusters make every index look perfect. Use your embeddings.
- **Timing with all threads and reporting it as latency.** Multi-threaded batch throughput is not what one user waits for. `main.py` times on one thread.
- **Passing float64 or non-contiguous arrays to FAISS.** It expects C-contiguous float32 (`np.ascontiguousarray(x, dtype=np.float32)`).
- **Using L2 metric on vectors you meant to compare by cosine.** Normalize and use inner product (or normalize and use L2, which gives the same ranking).
- **Training IVF on too few points.** FAISS warns below 39 points per centroid; lists become poor.
- **Expecting ANN to improve relevance.** It approximates exact search, mistakes included.

## Industry Reality Check

- **Established:** HNSW as the default index in most vector databases, IVF with compression for very large or memory-bound collections, and recall@k against exact search as the tuning metric.
- **Emerging:** disk-resident graph indexes for collections larger than RAM, and indexes designed to handle metadata filters inside the graph search.
- **Likely hype:** "you need a vector database with ANN from day one." The course corpus has 332 passages, which brute force searches in 0.014 ms. Add an index when measurements say so.

## Key Takeaways

- Exact search is O(n·d); ANN indexes search a small region and trade a little recall for large speedups.
- IVF scans the nprobe nearest of nlist k-means lists; misses happen at cell borders.
- HNSW walks a layered neighbor graph with a beam of efSearch candidates; M, efConstruction, and efSearch trade memory and time for recall.
- Here HNSW was 25x faster than exact at recall@10 0.934, and IVF's perfect recall at nprobe = 1 came from unrealistically clean clusters.
- Measure recall against a Flat index on your own data, and keep brute force for small or heavily filtered collections.

## Go Deeper

- 📄 **Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs**, Malkov and Yashunin (Advanced). The HNSW paper: layers, the neighbor-selection heuristic, and the parameters used everywhere today. [arxiv.org](https://arxiv.org/abs/1603.09320)
- 🛠 **FAISS wiki**, Meta AI Research (Intermediate). Index types, guidelines for choosing nlist and HNSW parameters, and product quantization. [github.com](https://github.com/facebookresearch/faiss/wiki)
- 🛠 **Sentence Transformers documentation**, SBERT.net (Beginner). The semantic search section shows how ANN libraries plug into embedding search at larger scale. [sbert.net](https://www.sbert.net/)

## Next

[05.04 — Vector Databases: Chroma and pgvector](../04-vector-databases/README.md)
