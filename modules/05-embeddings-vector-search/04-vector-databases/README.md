# 05.04 — Vector Databases: Chroma and pgvector
> Prerequisites: [05.03](../03-approximate-nearest-neighbor/README.md) | Time: 1.5 h | Requires: local (+ Docker for pgvector)
> Library versions: chromadb 1.5.9, psycopg 3.3.9, pgvector 0.5.1, PostgreSQL 17 with pgvector (Docker image pgvector/pgvector:pg17), sentence-transformers 6.3.0, numpy 2.5.5

## Learning Objectives

You will be able to:

1. List what a vector database adds on top of a vector index (persistence, updates, metadata, filtering, concurrency, backups) and decide when you need it.
2. Store, query, filter, upsert, and delete embeddings in a persistent Chroma collection, and convert its cosine distances into similarities.
3. Create a pgvector table with an HNSW index, run a parameterized nearest-neighbor query, and confirm from `EXPLAIN` that the index is used.
4. Explain why a metadata filter can change recall, and tell pre-filtering from post-filtering.
5. Choose between NumPy, FAISS, Chroma, and pgvector for a given workload, and plan for re-indexing when the embedding model changes.

## Connecting to What You Know

In 05.03 you built FAISS indexes. A FAISS index is like a B-tree you hold in a variable: fast
lookups, but nothing else. It has no table around it, no transactions, no `WHERE` clause, and
it disappears when the process exits unless you save it yourself. A **vector database** is the
rest of the database around that index. It stores each vector with an id, the original text,
and some metadata, keeps all of it on disk, lets you update and delete records, and combines
"nearest by meaning" with ordinary filters. You already know this split from relational
databases: the index makes lookups fast, and the database makes the data safe and queryable.
This lesson uses two very different vector databases. **Chroma** runs inside your Python process
and writes to a local folder, like SQLite. **pgvector** is an extension that adds a `vector`
column type and vector indexes to PostgreSQL, so vectors become one more column in tables you
already run.

## The Big Idea (Plain English)

Think of a library. In 05.03 you built a very fast finding aid: walk in with a question, and
it points you to the shelf with the most similar books. A vector database is the whole library
building around that finding aid. Each book has a catalog card: a call number (the id), the
book itself (the text), and facts written on the card such as language, department, and year
(the metadata). The finding aid knows where the books sit by meaning. The catalog cards let
you say "only books in the medical section" or "only books from this year".

The library also changes every day. New books arrive and get shelved. A revised edition
replaces the old one under the same call number. Withdrawn books leave the shelves. The
building has a fire alarm, a backup copy of the catalog, and staff who stop two people from
shelving the same book at the same moment. A finding aid alone does none of this.

Filters interact with the finding aid in a way that matters. Ask "the three books closest to
my question" and then keep only medical books, and you may end up with none: the three closest
happened to be in other sections. Ask "the three closest *among medical books*" and you get
three. The order of "filter" and "find nearest" changes the answer.

Where the analogy breaks down: a librarian understands what a book is about. A vector database
does not. It only compares the number lists you give it. If you change how those lists are
produced (a new embedding model), the old cards and the new questions no longer use the same
system, and the library must re-shelve every book.

## Where You've Seen This

- **Help-center and support search.** A support assistant searches help articles by meaning, filtered by product and language, and the articles are edited every week.
- **E-commerce "similar items".** Product vectors live next to price, stock, and category columns. A query asks for similar items that are in stock and under a price limit.
- **Multi-tenant SaaS assistants.** Every record carries a `tenant_id`. A filter on it keeps one customer's documents out of another customer's answers.
- **RAG systems (Module 06).** The retrieval step is a vector database query. The database you pick decides how you add documents, filter by permissions, and back up the data.

## How It Actually Works

### The problem: an index alone is not a system

In 05.02 the passage vectors were a NumPy matrix. In 05.03 they went into a FAISS index. Both
live in memory. Now picture the company documents in production:

- **The process restarts.** The matrix is gone. Re-embedding 332 passages takes seconds. Re-embedding ten million takes hours and costs money if you use a paid embedding API.
- **A policy changes.** The returns window goes from 60 days to 45. You must replace one passage's text *and* its vector. A FAISS index refers to vectors by position, not by your passage id, and HNSW indexes in FAISS do not support removing vectors.
- **A document is retired.** The 2026 holiday returns policy expires. Its passages must stop appearing in results now, not after the next nightly rebuild.
- **A question is scoped.** "Search only the returns policy" or "only this customer's documents". FAISS has no idea which document a vector came from.
- **Two writers run at once.** An ingestion job adds documents while a web server answers queries. Who sees what, and when?

Each problem has a database answer you already know: durable storage, primary keys, updates
by key, `WHERE` clauses, and transactions. A vector database applies them to vectors.

### Intuition, built step by step

**Step 1: the record.** Every vector database stores records with four parts:

| part | example from this lesson | job |
|---|---|---|
| **id** | `returns-policy.md#228` | primary key; how you update and delete |
| **vector** | 384 floats | what similarity search compares |
| **document** | the passage text | what you show the user or give an LLM |
| **metadata** | `{"doc": "returns-policy.md", "section": "...", "doc_type": "md"}` | what you filter on |

Chroma calls these `ids`, `embeddings`, `documents`, and `metadatas`. In pgvector they are
simply columns: `id text PRIMARY KEY`, `embedding vector(384)`, `body text`, and whatever other
columns you like (`doc`, `section`).

**Step 2: storage plus index.** The records live in durable storage: an SQLite file for Chroma,
ordinary table pages and a write-ahead log for PostgreSQL. The approximate nearest neighbor
index from 05.03 (HNSW in both stores here) sits next to the records and points back to them by
id. This is the same split as a table and its B-tree index.

```mermaid
flowchart LR
    APP[your code] -->|add / upsert / delete| API[database API]
    APP -->|query vector + filter| API
    API --> REC["record storage<br/>id, document, metadata"]
    API --> META["metadata / column indexes<br/>doc, tenant_id, date"]
    API --> VIDX["vector index (HNSW)<br/>points to ids"]
    REC --> DISK[("files on disk<br/>+ write-ahead log")]
    VIDX --> DISK
```

*What to notice:* the vector index is one component among several. Durability, updates, and
filters come from the parts around it.

**Step 3: queries return distances.** You send a query vector and a number of results. The
database returns the nearest ids, their documents and metadata, and a **distance** for each.
A distance is small for close vectors. That is the opposite of the cosine similarity you used
in 03.02 and 05.02, where large means close.

**Step 4: filters.** A query can carry a condition on metadata. Chroma's `where` uses a small
JSON vocabulary (`$eq`, `$ne`, `$gt`, `$in`, `$and`, `$or`, and others). pgvector uses plain SQL
`WHERE`. Where the filter runs, before or after the nearest-neighbor search, changes the result
(see below).

**Step 5: writes.** **Upsert** means "insert if this id is new, replace if it exists". It is
how you apply an edited document: recompute the vector from the new text and upsert under the
same id. **Delete** takes ids or a filter. Both must keep the vector index consistent with the
records.

### Precise definition: distance functions

Let q be the query vector and v a stored vector, both with d numbers. In this lesson every
vector is normalized to length 1 (03.02), so q · v is the cosine similarity.

- **Cosine distance:** 1 − cos(q, v). It ranges from 0 (same direction) through 1 (perpendicular) to 2 (opposite). Chroma uses it when the collection is created with `{"hnsw:space": "cosine"}`. pgvector's `<=>` operator returns it.
- **Squared L2 (Euclidean) distance:** ‖q − v‖² = the sum of (qᵢ − vᵢ)². Chroma's default space, `"l2"`, returns this. For unit vectors it equals 2 − 2 cos(q, v).
- **L2 distance:** ‖q − v‖, the square root of the above. pgvector's `<->` returns it.
- **Negative inner product:** −(q · v). pgvector's `<#>` returns it. The minus sign exists because PostgreSQL index scans return rows in ascending order, so "largest dot product first" has to become "smallest negative dot product first".

All four rank unit vectors in the same order. They differ in the numbers you read back. To turn
a Chroma or pgvector cosine distance into the similarity you know, compute 1 − distance. That
is exactly what `chroma_query()` does, and the SQL in `pg_search()` selects
`1 - (embedding <=> %(q)s) AS similarity`.

### Worked example by hand: one query, four distances

Use 2-d unit vectors so every number fits on a calculator. Query q = [0.6, 0.8].

| stored vector | q · v (cosine) | cosine distance 1 − cos (Chroma "cosine", pgvector `<=>`) | squared L2 2 − 2 cos (Chroma "l2") | L2 (pgvector `<->`) | negative inner product (pgvector `<#>`) |
|---|---|---|---|---|---|
| a = [0.8, 0.6] | 0.48 + 0.48 = 0.96 | 0.04 | 0.08 | √0.08 = 0.283 | −0.96 |
| b = [0.0, 1.0] | 0 + 0.8 = 0.80 | 0.20 | 0.40 | √0.40 = 0.632 | −0.80 |
| c = [−0.6, −0.8] | −0.36 − 0.64 = −1.00 | 2.00 | 4.00 | 2.000 | 1.00 |

Check the squared L2 for a directly: (0.6 − 0.8)² + (0.8 − 0.6)² = 0.04 + 0.04 = 0.08. Every
column ranks a, then b, then c. Now read a real row from the run: q01's top Chroma hit shows
cosine 0.500, so Chroma returned a cosine distance of 0.500, and 1 − 0.500 = 0.500. The q22 top
hit shows 0.617, from a distance of 0.383. The pgvector rows in step 9 show the same three
similarities for each question, because both stores received the same vectors.

If your vectors were *not* normalized, the columns would disagree: a long vector gets a large
dot product without pointing the right way. Pick the distance that matches how your embedding
model was trained (cosine for almost every text model), and use the same one in the index and
in the query.

### Filtering: pre-filter, post-filter, and recall

There are two ways to combine "nearest k" with a filter.

- **Post-filtering:** find the k nearest records, then drop the ones that fail the filter. Cheap to implement on top of any index. It can return fewer than k results, even zero.
- **Pre-filtering:** restrict the candidates to records that pass the filter, then find the k nearest among them. Always returns k results when at least k records match. Harder to make fast, because an HNSW graph was built over all records, and following it while skipping most nodes can strand the search.

**Worked example: post-filtering returns nothing.** Eight passages, their cosine similarity to
"how long do I have to return a jacket?", and the filter `doc = returns-policy.md`:

| passage | doc | similarity | global rank |
|---|---|---|---|
| r1 | care-guide-down-jacket.md | 0.50 | 1 |
| r2 | faq.html | 0.47 | 2 |
| r3 | shipping-policy-domestic.md | 0.44 | 3 |
| r4 | returns-policy.md | 0.41 | 4 |
| r5 | returns-policy.md | 0.39 | 5 |
| r6 | faq.html | 0.30 | 6 |
| r7 | returns-policy.md | 0.28 | 7 |
| r8 | care-guide-tent.md | 0.20 | 8 |

- Post-filter with k = 3: the top 3 are r1, r2, r3. None of them is from `returns-policy.md`. Result: **0 rows**.
- Pre-filter with k = 3: the candidates are r4, r5, r7. Ranked: r4 (0.41), r5 (0.39), r7 (0.28). Result: **3 rows**.

A common fix for post-filtering is to over-fetch: ask the index for 10k or 40 candidates, filter,
and keep the best k. That only works when the filter matches a decent share of the data. If
the filter keeps 1% of records, 40 candidates contain on average 0.4 matches.

This is not an invented scenario. The first three similarities match q01 in step 3, where the
top 3 contained no passage from `returns-policy.md`, the document the golden set names as the
answer source. It is the same retrieval miss you saw in 05.02. (The rank-2 passage,
`faq.html#70`, repeats the returns rule, but it is not the labeled source.) In step 4, a
related question ("Do I pay for the return shipping label?") with
`where={"doc": "returns-policy.md"}` returned three returns-policy passages, the best at 0.739,
the one that states the $7.50 return label fee. A filter is a precision tool: when your
application already knows the scope (the user is on the returns page, or a router classified
the question), the filter removes whole documents that compete on similarity but cannot be
right.

**How each store here behaves.** Chroma evaluates the `where` filter as part of the search, so
step 4 got its full three results. pgvector's HNSW index scan walks the graph, keeps a
candidate list of size `hnsw.ef_search` (default 40), and the `WHERE` clause is applied to
those rows as they come out. A selective filter can therefore return fewer rows than `LIMIT`.
Recent pgvector releases (0.8.0 and later) add **iterative index scans**
(`SET hnsw.iterative_scan = relaxed_order`), which keep scanning the graph until enough rows
pass the filter. Other options are a raised `hnsw.ef_search`, a partial index per common filter
value, or table partitioning by tenant. At 332 rows, the planner prefers an exact sequential scan
anyway, so step 10's `WHERE doc LIKE 'care-guide-%'` is exact.

```mermaid
flowchart TB
    Q[query vector + filter doc = returns-policy.md] --> POST & PRE
    subgraph POST [post-filter]
        P1[HNSW: nearest 3 of all 8] --> P2[r1, r2, r3] --> P3[drop non-matching] --> P4[0 results]
    end
    subgraph PRE [pre-filter]
        F1[candidates: r4, r5, r7] --> F2[rank by similarity] --> F3[r4, r5, r7: 3 results]
    end
```

*What to notice:* both paths use the same similarities. Only the order of "filter" and
"take the top k" differs, and it decides whether the user gets an answer.

### Updates and deletes inside an HNSW graph

An HNSW graph (05.03) connects each vector to a few dozen neighbors. Removing a node would
leave holes in the paths other searches follow. So deletes are usually **soft**: the record is
marked with a **tombstone** (a "deleted" flag), searches skip it in the results but may still
walk through it, and the space is reclaimed later by a rebuild or compaction. An upsert with a
new vector is a delete plus an insert.

PostgreSQL adds its own layer. Its storage never overwrites rows in place: an `UPDATE` writes
a new row version and leaves the old one as a dead tuple, so readers in other transactions keep
a consistent view (this is **MVCC**, multi-version concurrency control). `VACUUM` later removes
dead tuples from the table and the HNSW index. For tables with heavy churn, the pgvector docs
note that vacuuming an HNSW index can be slow and suggest rebuilding it with
`REINDEX INDEX CONCURRENTLY` first.

The practical consequence for you: a workload that rewrites most of its vectors every day
(re-embedding everything nightly, for example) is better served by building a fresh
collection or table and switching to it than by upserting every row in place.

In step 5 of the run, one upsert replaced `returns-policy.md#228` with the 45-day text and a
new vector, and a delete by filter removed the 8 passages of `holiday-returns-2026.md`
(332 → 324 records). Step 6 closed the client, cleared Chroma's in-process cache, and reopened
the folder: 324 records, the update and the delete both survived.

### pgvector specifics

**The type.** `vector(384)` is a fixed-dimension column of 4-byte floats. PostgreSQL rejects an
insert with any other length, which catches "wrong embedding model" bugs at write time. Each
value takes 4 × 384 + 8 = 1,544 bytes. pgvector can store up to 16,000 dimensions, but its HNSW
and IVFFlat indexes accept up to 2,000 for the `vector` type. The extension also has `halfvec`
(2-byte floats, half the storage), `bit`, and `sparsevec`.

**Operators and operator classes.** An index is built for one distance. `vector_cosine_ops`
serves `<=>`, `vector_l2_ops` serves `<->`, and `vector_ip_ops` serves `<#>`. A query that
sorts with a different operator than the index was built for cannot use the index and silently
falls back to a full scan. The lesson builds:

```sql
CREATE INDEX passages_embedding_hnsw ON passages USING hnsw (embedding vector_cosine_ops);
```

and queries with `ORDER BY embedding <=> %(q)s LIMIT %(k)s`. Index use requires that exact
shape: `ORDER BY <distance expression> LIMIT n`, ascending.

**HNSW vs IVFFlat in pgvector.** Both are the algorithms from 05.03.

| | HNSW | IVFFlat |
|---|---|---|
| build parameters | `m` (links per node, default 16), `ef_construction` (default 64) | `lists` (number of clusters) |
| query parameter | `SET hnsw.ef_search = 40` (default) | `SET ivfflat.probes = 1` (default) |
| build | slower, more memory | faster, less memory |
| empty table | can be created first; inserts update it | needs data first: clusters are learned from existing rows |
| speed-recall trade-off | usually better | lower recall at the same speed |

The pgvector README suggests `lists` = rows / 1000 for up to one million rows. Start with HNSW
unless build time or memory is the constraint.

**Reading the EXPLAIN plan.** Step 11 printed:

```text
Limit  (cost=338.49..341.09 rows=3 width=35)
  ->  Index Scan using passages_embedding_hnsw on passages  (cost=338.49..626.64 rows=332 width=35)
        Order By: (embedding <=> '[0.061176084,...]'::vector)
```

Read it bottom-up, inner node first. The `Index Scan using passages_embedding_hnsw` line is the
proof that the HNSW index is used. `Order By: (embedding <=> ...)` shows the query vector as a
`vector` literal (shortened here; the real line lists all 384 numbers). `cost=A..B` is in the
planner's arbitrary units: A is the cost before the first row comes out, B the cost to produce
all rows. `rows` is the planner's estimate, and `width` the average output row size in bytes.
The `Limit` node stops after 3 rows, so its total cost is the start cost plus 3/332 of the
scan's remaining work: 338.49 + (626.64 − 338.49) × 3 / 332 = 338.49 + 2.60 = 341.09, which is
the number shown. The lesson sets `enable_seqscan = off` for this one statement. Without it,
the planner would pick a sequential scan for a 332-row table, which is the correct choice at
this size and the reason a small test database "never uses the index".

**Parameterized queries.** Every value in the lesson's SQL is a placeholder (`%(q)s`,
`%(k)s`, `%(pattern)s`) passed separately to `cur.execute(query, params)`. psycopg sends the
values apart from the SQL text, so a passage, a filter, or a user question containing
`'; DROP TABLE passages; --` is just data. Building SQL with f-strings from user input is a
**SQL injection** vulnerability. The dimension in `vector(384)` is a type modifier, which
cannot be a bound parameter, so `create_table()` composes it with `psycopg.sql` from a value
forced through `int()`. `register_vector(conn)` teaches psycopg to send NumPy arrays as the
`vector` type and read them back as arrays.

**Storage from the run.** Step 12 reported 332 rows, 1472 kB for the table with its indexes and
TOAST storage, and 672 kB for the HNSW index alone. The raw vectors are
332 × 1,544 bytes = 512,608 bytes, about 501 kB. The HNSW index holds a copy of every vector
plus its neighbor links: 672 kB / 332 rows is about 2,073 bytes per row, so roughly 530 bytes
per row go to links and page overhead. The remaining 800 kB is the table itself (vectors stored
inline, plus text) and the primary key index. Scale it up: one million 384-dimension vectors
are about 1.5 GB of raw vector data before any index. Chroma's folder after step 6 held 5 files
and 2,320 KB for its 324 remaining records.

### The real advantage of pgvector: transactions and joins

Vectors inside PostgreSQL take part in everything else PostgreSQL does. A product description
and its embedding update in the same transaction, so no query ever sees new text with an old
vector. A `JOIN` to a permissions table or an orders table filters results by business rules
that live nowhere near the vector store. Backups, replication, point-in-time recovery, access
control, and monitoring are the ones your team already runs.

```mermaid
sequenceDiagram
    participant App
    participant PG as PostgreSQL (one transaction)
    App->>PG: BEGIN
    App->>PG: UPDATE products SET description = ... WHERE id = 42
    App->>PG: UPDATE passages SET body = ..., embedding = ... WHERE id = 'p42'
    App->>PG: COMMIT
    Note over PG: readers see both changes or neither
    App->>PG: SELECT p.id FROM passages p JOIN products pr ON ... WHERE pr.in_stock ORDER BY p.embedding <=> $q LIMIT 5
```

*What to notice:* with a separate vector store, those two updates go to two systems, and a
crash between them leaves text and vector out of sync. Here the database guarantees they match.

### Interpreting the trade-off table and choosing a store

Step 13 prints the comparison. Read the "scale" row as rough orders of magnitude for one
machine, not benchmarks run by this lesson.

- **NumPy in memory** (05.02): exact, no setup, up to about a million vectors. You handle saving, updates, and filters yourself. Right for notebooks, tests, and small tools.
- **FAISS** (05.03): the fastest raw search and the widest choice of index types, scaling past 100 million vectors. It is a library, so persistence, ids for updates, and filtering are your code.
- **Chroma**: a document store with built-in persistence and metadata filters, embedded in your process. Right for prototypes, desktop tools, and single-service applications.
- **pgvector**: a database to operate, with SQL filters, joins, transactions, and the backup and replication tooling of PostgreSQL. Right when your data already lives in PostgreSQL, which is common.

Dedicated vector database servers (managed services and self-hosted clusters) exist for very
large or very high-traffic collections. They add sharding and tuned filtered search, at the cost
of one more system to keep in sync with your source of truth.

### Why it is designed this way

- **Why store the document text next to the vector?** A vector cannot be turned back into text. Without the text, every search result needs a second lookup elsewhere.
- **Why compute embeddings yourself (`embedding_function=None`)?** Chroma can embed text for you with a default model. The lesson turns that off so the same embedder handles documents and queries, nothing downloads a different model behind your back, and Chroma and pgvector rank with identical vectors.
- **Why approximate indexes and not exact search?** Exact search costs grow linearly with the number of vectors (05.02). Approximate indexes trade a little recall for sub-linear cost (05.03). Small tables can stay exact.
- **Why soft deletes?** Rebuilding a graph on every delete would make writes extremely expensive. Tombstones keep writes cheap and push the cost into occasional maintenance.

### Variants and related ideas

- **Hybrid search** combines vector similarity with keyword scoring (next lesson, 05.05).
- **Multi-tenancy patterns:** one collection with a `tenant_id` filter, one collection per tenant, or one PostgreSQL schema per tenant.
- **Quantized storage:** `halfvec` in pgvector, or product quantization in FAISS (05.03), to cut memory.
- **Managed vector services:** the same data model offered as a hosted API.

### Failure modes and limits

- **Changing the embedding model.** Vectors from two models are not comparable (03.02). A new model means re-embedding every record, usually into a new collection or table, then switching reads over. Store the model name and version in metadata (or a column) so you can detect mixed vectors.
- **Stale duplicates.** The step-5 upsert changed the returns window to 45 days in `returns-policy.md#228`, but `faq.html#70` still says 60 days. The database did exactly what it was told. Keeping content consistent across documents is an ingestion problem (Module 06).
- **Distance mismatch.** An index built with `vector_cosine_ops` and a query that sorts by `<->` gives a full scan, not an error. Check `EXPLAIN`.
- **Filtered queries returning too few rows** with approximate indexes. Test filtered queries with realistic filter selectivity.
- **Memory.** HNSW performs well when the index fits in RAM. Estimate size before you choose instance types.

### Check your understanding

1. Chroma returns a distance of 0.25 for a passage in a collection created with `{"hnsw:space": "cosine"}`. What is the cosine similarity? What would Chroma's default `"l2"` space have returned for the same unit vectors?

<details><summary>Answer</summary>

Similarity = 1 − 0.25 = 0.75. Squared L2 for unit vectors is 2 − 2 × 0.75 = 0.50.

</details>

2. You ask for the top 5 results with a filter `tenant_id = 'acme'`, and acme owns 2% of the records. Your store post-filters the top 5. How many results do you expect, and what are two fixes?

<details><summary>Answer</summary>

On average 5 × 0.02 = 0.1 results, so usually none. Fixes: pre-filter (or a store that filters during the search, such as pgvector's iterative index scans), over-fetch many more candidates, or isolate tenants in their own collection, partition, or partial index.

</details>

3. A teammate's pgvector query is slow. The index is `USING hnsw (embedding vector_cosine_ops)` and the query ends in `ORDER BY embedding <-> %(q)s LIMIT 5`. What is wrong, and how would you confirm it?

<details><summary>Answer</summary>

`<->` is L2 distance, and the index serves only `<=>` (cosine distance), so the planner cannot use it and scans the table. Run `EXPLAIN` on the query: there will be no `Index Scan using ...hnsw` line. Change the operator to `<=>` (or build an index with `vector_l2_ops`).

</details>

4. Why does the lesson compose `vector(384)` with `psycopg.sql` instead of passing 384 as a `%s` parameter, and why is that still safe?

<details><summary>Answer</summary>

A type modifier is part of the SQL statement's structure, and bound parameters can only stand for values. The number is forced through `int()` before it is composed, so it can only ever be digits. All actual data (ids, text, vectors, filters) still goes through parameters.

</details>

5. You switch from `all-MiniLM-L6-v2` to a 768-dimension model. List what must change in a pgvector setup.

<details><summary>Answer</summary>

Every passage must be re-embedded with the new model, the column becomes `vector(768)` (in a new table or column), the HNSW index is rebuilt, and queries must be embedded with the new model too. Keeping the model name in a column lets you verify that no old vectors remain before you switch reads.

</details>

## Code Walkthrough

- **Step 1:** `split_passages(load_documents())` from `common/docs.py` gives 332 passages. `embedding_text()` prefixes each passage with its section heading. The vectors are computed once and given to both stores.
- **`open_chroma()` and `create_collection()`:** a `PersistentClient` writes to `.cache/chroma`. The collection is created with `metadata={"hnsw:space": "cosine"}` and `embedding_function=None`.
- **`add_passages()` and `passage_metadata()`:** ids, vectors, documents, and metadata go in as four parallel lists. Metadata values must be `str`, `int`, `float`, or `bool`.
- **`chroma_query()`:** results come back as lists of lists, one inner list per query vector. The function converts each distance into `similarity = 1.0 - distance`.
- **Step 5:** `collection.upsert()` with a re-embedded revised passage, then `collection.delete(where={"doc": RETIRED_DOC})`.
- **Step 6:** `drop_cached_chroma_clients()` forces a real reopen from disk, as a second process would do.
- **`connect_pg()`:** returns `None` with a clear message when no database is reachable, so Part B is skipped and the script still exits with code 0. `mask_dsn()` hides the password before printing.
- **`create_table()`, `insert_passages()`, `create_index()`:** `CREATE EXTENSION vector`, a `vector(384)` column, one transaction for the bulk insert (`conn.transaction()`), then the HNSW index and `ANALYZE`.
- **`pg_search()`:** the parameterized nearest-neighbor query, with an optional `WHERE doc LIKE %(pattern)s`.
- **`explain_plan()`:** turns off sequential scans for one statement and prints the plan.
- **`part_c_trade_offs()`:** prints the comparison table.

## Run It

```bash
docker compose -f modules/05-embeddings-vector-search/04-vector-databases/docker-compose.yml up -d   # optional: enables Part B
uv run python modules/05-embeddings-vector-search/04-vector-databases/main.py
```

Without the container, Part B prints `skipped: start it with docker compose ...` and the rest
runs. Stop the database with `docker compose -f <same file> down` (add `-v` to delete its data).
In CI, Part B ran against the `pgvector/pgvector:pg17` service container.

Output (captured in CI; trimmed):

```text
[Step 1] Load passages and embed them once
------------------------------------------------------------------------
  passages                     332
  embedder                     sentence-transformers/all-MiniLM-L6-v2
  dimensions                   384

[Step 2] Chroma: create a persistent collection with cosine distance and add passages
------------------------------------------------------------------------
  ...
  collection                   company_docs  metadata={'hnsw:space': 'cosine'}
  records                      332

[Step 3] Chroma: query three golden questions (n_results=3)
------------------------------------------------------------------------

  q01: I bought a jacket online and never wore it, tags still on. How long do I have to send it back?
  expected source: returns-policy.md
  rank  passage id                       cosine  right doc  text
  ----  -------------------------------  ------  ---------  --------------------------------------------
  1     care-guide-down-jacket.md#22     0.500   no         Store the jacket uncompressed, on a wide ...
  2     faq.html#70                      0.465   no         Unused items in their original condition ...
  3     shipping-policy-domestic.md#250  0.442   no         If tracking has not updated for 5 busines...
  ...
  q22: Would the Ridgeline 2P work for a snowy January trip?
  expected source: spec-sheet-ridgeline-2p-tent.html
  rank  passage id                             cosine  right doc  text
  ----  -------------------------------------  ------  ---------  --------------------------------------------
  1     faq.html#78                            0.617   no         The Ridgeline 2P is a three-season tent. ...
  2     spec-sheet-ridgeline-2p-tent.html#298  0.555   yes        The Ridgeline 2P is a good fit for two hi...
  3     spec-sheet-ridgeline-2p-tent.html#293  0.469   yes        The Ridgeline 2P is a freestanding, doubl...

[Step 4] Chroma: metadata filters narrow the search before ranking
------------------------------------------------------------------------

  "Do I pay for the return shipping label?"  where={"doc": "returns-policy.md"}
  rank  passage id             cosine  right doc  text
  ----  ---------------------  ------  ---------  --------------------------------------------
  1     returns-policy.md#232  0.739              A return shipping fee of $7.50 is deducte...
  2     returns-policy.md#231  0.565              1. Sign in to your account and open the o...
  3     returns-policy.md#234  0.445              Exchanges for a different size or color o...
  ...

[Step 5] Chroma: upsert a changed passage, delete a retired document
------------------------------------------------------------------------
  upserted id                  returns-policy.md#228
  stored text now              Unused items in their original condition can be returned within 45 ...
  deleted holiday-returns-2026.md 332 -> 324 records

[Step 6] Chroma: reopen the database from disk
------------------------------------------------------------------------
  on disk                      5 files, 2,320 KB
  records after reopen         324 (expected 324)
  update survived              True
  delete survived              True

[Step 7] pgvector: connect
------------------------------------------------------------------------
  ...
  server version               170012

[Step 8] pgvector: create the table, bulk insert, build an HNSW index
------------------------------------------------------------------------
  column type                  vector(384)
  index                        passages_embedding_hnsw USING hnsw (embedding vector_cosine_ops)

[Step 10] pgvector: an ordinary SQL filter combined with vector order
------------------------------------------------------------------------

  "How do I dry it after a wet trip?"  WHERE doc LIKE 'care-guide-%'
  rank  passage id                    cosine  right doc  text
  ----  ----------------------------  ------  ---------  --------------------------------------------
  1     care-guide-down-jacket.md#21  0.547              Tumble dry on the lowest heat setting wit...
  2     care-guide-tent.md#49         0.483              Dry the tent completely before storage, e...
  3     care-guide-merino.html#40     0.470              Lay the base layer flat to dry, or hang i...

[Step 11] pgvector: EXPLAIN shows the index in the plan
------------------------------------------------------------------------
  Limit  (cost=338.49..341.09 rows=3 width=35)
    ->  Index Scan using passages_embedding_hnsw on passages  (cost=338.49..626.64 rows=332 width=35)
  ...
  uses the HNSW index          True

[Step 12] pgvector: row count and storage
------------------------------------------------------------------------
  rows                         332
  table + indexes + TOAST      1472 kB
  HNSW index alone             672 kB

[Step 13] Choosing a vector store
------------------------------------------------------------------------
                       NumPy in memory  FAISS                 Chroma                   pgvector
  -------------------  ---------------  --------------------  -----------------------  -----------------------------
  setup                none             pip package           pip package              a Postgres server + extension
  persistence          you save files   you save index files  built in (local folder)  built in, WAL, backups
  filtering            your own code    by id ranges only     metadata where           any SQL: WHERE, JOIN
  transactions/joins   no               no                    no                       yes, with your other tables
  scale (one machine)  ~1M exact        100M+ (IVF/PQ/HNSW)   ~millions                ~10M+ with HNSW
  ops burden           none             low (a library)       low (embedded)           medium (a database to run)
```

The step 9 pgvector results (not shown) list the same passages and the same similarities as
step 3, because both stores rank the same vectors with the same distance.

## Experiment

1. Remove `metadata={"hnsw:space": "cosine"}` from `create_collection()` so Chroma uses its default squared L2. Do the rankings change? Check that each distance now equals 2 − 2 × cosine.
2. Run q01 again with `where={"doc": "returns-policy.md"}`. Where does the returns-policy passage that states the 60-day (now 45-day) window land, and with what similarity?
3. In `pg_search()`, change `<=>` to `<->` and rerun `explain_plan()` with the same change. Is `uses the HNSW index` still `True`?
4. Add a column `model text NOT NULL` to the pgvector table, fill it with the embedder's model name, and add `WHERE model = %(model)s` to the search. This is the guard against mixing embedding models.
5. After a run, open the collection in a Python session (`get_collection(open_chroma(path))`) and call `add()` with an id that already exists, then `upsert()` with the same id and new text. Which call changes the stored record?

## Exercises

Open `exercises.py`.

1. **Easy:** `to_pgvector_literal(vector)` returns the text form pgvector accepts (`"[0.1,0.2]"`) and rejects empty vectors, NaN, and infinity.
2. **Medium:** `build_where(filters)` turns simple filters into a Chroma `where` dict, using `$in` for lists and `$and` for several keys.
3. **Hard:** `InMemoryVectorStore` with `upsert`, `delete`, `query` (pre-filtered, so k results come back whenever k records match), and `len`.

```bash
uv run pytest modules/05-embeddings-vector-search/04-vector-databases --target=exercises
```

## Common Pitfalls

- **Reading a distance as a similarity.** Chroma and pgvector return distances: smaller is closer. Convert with 1 − distance for cosine.
- **Letting the store embed for you with a different model.** If Chroma embeds documents with its default model and you embed queries with yours, every score is meaningless. Pass vectors explicitly, or configure one embedding function everywhere.
- **Updating text without updating the vector.** Always recompute the vector from the stored text in the same upsert or transaction.
- **Expecting the index to be used on a tiny table.** PostgreSQL correctly picks a sequential scan for a few hundred rows. Test index plans on realistic data volumes.
- **Index operator class does not match the query operator.** `vector_cosine_ops` needs `<=>`. A mismatch produces a full scan, not an error.
- **f-strings in SQL.** Pass every value as a parameter. Only identifiers and type modifiers you control may be composed, through `psycopg.sql`.
- **Post-filtering a selective filter.** Expect missing results. Measure filtered queries separately.
- **No record of the embedding model.** Without a model name and version per record, you cannot tell whether a re-index finished.

## Industry Reality Check

- **Established:** storing embeddings with ids, text, and metadata in a persistent store; HNSW as the default index; pgvector for teams that already run PostgreSQL; metadata filters for tenant isolation and permissions.
- **Emerging:** better filtered approximate search (iterative scans, filter-aware graphs), compressed vector types such as `halfvec`, and hybrid keyword-plus-vector search built into the database.
- **Likely hype:** "you need a dedicated vector database for any AI feature." Most applications have thousands to a few million vectors, which NumPy, an embedded store, or pgvector handles well. Retrieval quality depends far more on chunking, embedding choice, and evaluation (Module 06) than on the brand of store.

## Key Takeaways

- A vector database is a vector index plus the database around it: persistence, ids for upserts and deletes, metadata, filters, and concurrency.
- Stores return distances. For cosine, similarity = 1 − distance, and an index only serves the operator it was built for.
- The order of filtering and top-k changes results. Post-filtering can return nothing, and a scoped filter turned the step-4 search into three relevant returns-policy passages.
- pgvector's main advantage is that vectors share transactions, joins, backups, and access control with your business tables.
- Changing the embedding model means re-embedding and re-indexing everything, so record the model with every vector.

## Go Deeper

- 🛠 **pgvector README**, pgvector contributors (Intermediate). The reference for the operators, HNSW and IVFFlat options, filtering, iterative scans, and performance tuning used in this lesson. [github.com](https://github.com/pgvector/pgvector)
- 🛠 **Chroma documentation**, Chroma (Beginner). Collections, metadata filters, persistence, and client modes, with current API details. [docs.trychroma.com](https://docs.trychroma.com/)
- 🛠 **Using EXPLAIN**, PostgreSQL Global Development Group (Intermediate). How to read plan nodes, costs, and row estimates, which you need for every pgvector performance question. [postgresql.org](https://www.postgresql.org/docs/current/sql-explain.html)

## Next

[05.05 — Hybrid Search: BM25, Vectors, and Rank Fusion](../05-hybrid-search/README.md)
