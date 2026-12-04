# Module 05 — Embeddings and Vector Search

Turning documents into vectors and finding the right ones fast: generating and caching
embeddings, exact search and how to measure retrieval quality, approximate nearest-neighbor
indexes, vector databases, and hybrid keyword + vector search. Every lesson runs on the
course's company document set (`data/company-docs/`, 30 documents) and is scored against a
hand-written golden set of 40 questions.

**Time:** about 5 hours · **Runs on:** local CPU (+ Docker for pgvector in 05.04) · **Install:** `make setup MODULE=05` (or `uv sync --inexact --group python --group llm --group nlp --group vector`); for pgvector run `docker compose -f modules/05-embeddings-vector-search/04-vector-databases/docker-compose.yml up -d`

## Learning objectives

By the end of this module you will be able to:

- Embed a document collection in batches, cache the vectors, and estimate their memory cost.
- Build brute-force semantic search and measure it with recall@k and MRR on a golden set.
- Explain how HNSW and IVF indexes trade recall for speed, and tune their parameters.
- Store, filter, update, and query vectors in Chroma and in Postgres with pgvector.
- Implement BM25 and reciprocal rank fusion, and decide when hybrid search is worth it.

## Lessons

| ID | Lesson | What you build | Time | Requires |
|---|---|---|---|---|
| 05.01 | [Generating Embeddings](01-generating-embeddings/README.md) | Batched, cached embeddings for 332 passages; truncation and memory measured | 1 h | Local |
| 05.02 | [Brute-Force Semantic Search](02-brute-force-search/README.md) | Exact search with recall@1 0.556, recall@5 0.917, MRR 0.719 | 1 h | Local |
| 05.03 | [Approximate Nearest Neighbor Search](03-approximate-nearest-neighbor/README.md) | FAISS Flat vs HNSW vs IVF benchmark, and greedy graph search from scratch | 1 h 15 min | Local |
| 05.04 | [Vector Databases: Chroma and pgvector](04-vector-databases/README.md) | Persistent stores with metadata filters, upserts, deletes, and an HNSW index in Postgres | 1 h 15 min | Local + Docker |
| 05.05 | [Hybrid Search: BM25, Vectors, and Rank Fusion](05-hybrid-search/README.md) | BM25 from scratch, RRF, and weighted fusion, all measured | 1 h | Local |

## Industry Reality Check

- **Established:** dense embeddings plus a vector index for semantic search, metadata filters, golden-set evaluation with recall@k and MRR, and HNSW as the default index type.
- **Emerging:** vector search built into general-purpose databases (pgvector and others) instead of separate systems, quantized vectors to cut memory, and learned sparse retrievers that blend keyword and meaning.
- **Likely hype:** "you need a dedicated vector database." For tens of thousands to a few million passages, NumPy, an embedded store, or your existing Postgres is often enough. Measure first, as this module does.

## Next module

[Module 06 — Retrieval-Augmented Generation](../06-rag/README.md)
