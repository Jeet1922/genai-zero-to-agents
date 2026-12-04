# 05.02 — Brute-Force Semantic Search
> Prerequisites: [05.01](../01-generating-embeddings/README.md) | Time: 1 h | Requires: local
> Library versions: sentence-transformers 6.3.0, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Implement exact semantic search as one matrix-vector product followed by a top-k selection, and state its cost as O(n·d).
2. Compute recall@k and mean reciprocal rank (MRR) by hand and in code for a set of golden questions.
3. Read a retrieval quality report broken down by question type and explain where and why ranking fails.
4. Explain why a fixed similarity threshold for "no good answer" rejects good questions, using the measured score overlap.
5. Describe what makes a golden question set useful for measuring retrieval.

## Connecting to What You Know

Brute-force vector search is a full table scan. A SQL query with no usable index reads every row,
computes a predicate, and returns the matches; it is simple, always correct, and its cost grows
with the table size. Here every "row" is a passage vector, the "predicate" is a dot product with
the query vector, and instead of filtering you sort by score and keep the top k, like
`ORDER BY score DESC LIMIT k`. Measuring retrieval quality against golden questions is a test
suite with expected outputs, except the assertion is "the right document is in the top k"
and the result is a pass rate, not pass or fail.

## The Big Idea (Plain English)

Imagine a reference librarian with a stack of index cards, one per paragraph of every company
document. A visitor asks a question. The librarian writes the question on a card in the same
"language" as the others, then compares the question card with every card in the stack, one by
one, giving each a closeness score. At the end they hand over the five closest cards. That is
brute-force search: compare with everything, keep the best.

To know whether the librarian is any good, you prepare an exam: forty questions where you
already know which document holds the answer. For each question you check whether the right
document is the top card (recall@1), somewhere in the top five (recall@5), and how high it
ranked on average (MRR). The exam also includes a few questions that no document answers, to see
whether the librarian can tell when nothing fits.

The librarian's weakness shows up fast: they judge closeness by topic and wording, not by
whether the card actually answers the question. Ask "how long do I have to send back a jacket?"
and a card about how long to store a jacket scores high because it shares "jacket" and "long".
And they always hand over five cards, even when none of them is relevant.

Where the analogy breaks down: the computer does not compare cards one by one; it compares the
question with all 332 cards in a single matrix multiplication, in 0.014 ms. And the "closeness
score" is a cosine between 384-number vectors, not a judgment anyone can explain card by card.

## Where You've Seen This

Small RAG systems, internal document search over a few thousand pages, and prototypes almost
always start with exactly this: a NumPy matrix in memory and one matrix product per query. Many
vector databases run the same exact scan when a collection is small or when a filter leaves only
a few candidates. Teams that build search for a living (e-commerce, help centers) keep a golden
set of queries with known answers and track recall and MRR on every change, the same way they
track test coverage.

## How It Actually Works

### The problem: "find similar" needs a ranking and a way to grade it

05.01 produced a (332, 384) matrix of unit-length passage vectors. A user's question arrives as
one more unit vector. Two questions follow. How do we find the passages most similar to the
question, fast and exactly? And how do we know the result is any good? Without a measurement,
every change to chunking, models, or prompts is guesswork. This lesson answers both: exact search
by matrix product, and quality measured with recall@k and MRR on 40 golden questions.

### Intuition, built step by step

**Step 1: one comparison is one dot product.** Because every vector has length 1, the cosine
similarity between the query q and a passage vector p is just their dot product, q · p (03.02).

**Step 2: stack the passages into a matrix.** Put passage vectors as rows of a matrix M with n
rows and d columns. Multiplying M by q (a matrix-vector product) computes the dot product of q
with every row at once, giving a vector of n scores.

**Step 3: keep the best k.** Sort the scores from high to low and return the first k row
indices. Those are the **top-k** results.

**Step 4: grade the ranking.** For questions where you know the relevant documents, check where
they appear in the ranking. Averaged over many questions, that becomes the metrics below.

### Precise definition

**Search.** Let M be the passage matrix, shape (n, d), with unit-length rows, and q the unit
query vector, shape (d,). Then

s = M q, where s_i = Σⱼ M_ij q_j for i = 1 … n

- s has shape (n,); s_i is the cosine similarity between passage i and the query, between −1 and 1.
- Each s_i takes d multiplications and d − 1 additions, so the whole product costs about n × d multiply-adds. That is written **O(n·d)**: double the passages or the dimension, double the work.
- **Top-k** returns the indices of the k largest values in s, best first.

In NumPy (the `search()` function in `main.py`):

```python
scores = matrix @ query  # (n,) cosine with every passage
top = np.argpartition(-scores, k - 1)[:k]  # the k best, in no particular order: O(n)
top = top[np.argsort(-scores[top])]  # sort only those k: O(k log k)
```

**Relevance.** In this lesson a retrieved passage is **relevant** to a golden question if its
document is in that question's `source_docs` list. Relevance is judged per document, not per
passage.

**recall@k (hit-rate form, used by `main.py`).** For a set of Q questions:

recall@k = (number of questions with at least one relevant document in the top k) / Q

It answers "how often does the answer reach the context window, if we pass k passages?"
In RAG one relevant passage is usually enough to answer, which is why this form is common.

**recall@k (fraction form, used by exercise 2).** For one question with a set R of relevant
documents and the set T_k of documents in the top k:

recall@k = |T_k ∩ R| / |R|

the share of all relevant documents that were found. The two forms agree when each question has
exactly one relevant document. They differ for multi-document questions: if R = {a, b} and only
a is in the top 5, the hit-rate form scores 1 and the fraction form scores 0.5.

**Reciprocal rank and MRR.** For one question, the **reciprocal rank** is 1 / (position of the
first relevant result), where position 1 is the top; it is 0 if no relevant result appears at
all. **Mean reciprocal rank (MRR)** is the average over questions. Rank 1 gives 1, rank 2 gives
0.5, rank 3 gives 0.333, rank 10 gives 0.1. MRR rewards putting the answer first, which recall@k
ignores. `main.py` ranks every passage for every question, so MRR sees the full ranking.

### Worked example by hand: 4 passages, 3 dimensions

Pretend the vectors have three readable axes [returns, shipping, jacket care]. Every vector below
has length exactly 1 (for example, 0.48² + 0.6² + 0.64² = 0.2304 + 0.36 + 0.4096 = 1).

| passage | returns | shipping | jacket care |
|---|---|---|---|
| P1 returns policy | 0.8 | 0.6 | 0.0 |
| P2 shipping policy | 0.0 | 1.0 | 0.0 |
| P3 jacket care guide | 0.6 | 0.0 | 0.8 |
| P4 warranty policy | 0.48 | 0.6 | 0.64 |

The query "can I send back a jacket?" is q = [0.8, 0.0, 0.6]. Its relevant document is P1.

**Matrix-vector product, one row at a time:**

- s₁ = 0.8 × 0.8 + 0.6 × 0.0 + 0.0 × 0.6 = 0.64
- s₂ = 0.0 × 0.8 + 1.0 × 0.0 + 0.0 × 0.6 = 0.00
- s₃ = 0.6 × 0.8 + 0.0 × 0.0 + 0.8 × 0.6 = 0.48 + 0.48 = 0.96
- s₄ = 0.48 × 0.8 + 0.6 × 0.0 + 0.64 × 0.6 = 0.384 + 0.384 = 0.768

That is 4 × 3 = 12 multiply-adds, n × d.

**Ranking:** P3 (0.96), P4 (0.768), P1 (0.64), P2 (0.00). The top 2 are P3 and P4. The relevant
passage P1 is at position 3, so this query's hit@1 = 0, hit@2 = 0, hit@5 = 1, and reciprocal
rank = 1/3 = 0.333. The jacket care guide wins because the query is mostly about jackets by the
numbers, which is the same failure the real run shows below.

**Metrics over three questions.** Suppose a second question has its relevant document at
position 1, and a third has it at position 7:

| question | first relevant at | hit@1 | hit@5 | reciprocal rank |
|---|---|---|---|---|
| Q1 (the jacket query) | 3 | 0 | 1 | 1/3 = 0.333 |
| Q2 | 1 | 1 | 1 | 1/1 = 1.000 |
| Q3 | 7 | 0 | 0 | 1/7 = 0.143 |
| **mean** | | **0.333** | **0.667** | **0.492** |

recall@1 = 1/3 = 0.333. recall@5 = 2/3 = 0.667. MRR = (1/3 + 1 + 1/7) / 3 = (31/21) / 3 = 0.492.
Note that Q3 still contributes 0.143 to MRR even though it missed the top 5, because `main.py`
ranks every passage.

```mermaid
flowchart LR
    Q["query text"] --> E["embed + normalize<br/>q: (384,)"]
    M["passage matrix M<br/>(332, 384), built once"] --> P["s = M @ q<br/>(332,) scores"]
    E --> P
    P --> K["argpartition: top k<br/>then sort those k"]
    K --> R["k passages, best first"]
```

*What to notice:* the matrix is built once at startup; each query costs one embedding call and
one matrix-vector product.

### Top-k without sorting everything: argpartition vs sort

A full sort of n scores costs O(n log n). We only need the best k, usually 5 to 20.
`np.argpartition(-scores, k - 1)` rearranges the indices so the k best come first, in
arbitrary order, in O(n) time on average: it works like quicksort but recurses only into the side
that contains position k. Sorting just those k costs O(k log k). Total O(n + k log k). At n = 332
the difference is invisible. At n = 10 million and k = 10, a full sort does roughly
n × log₂ n ≈ 10,000,000 × 23 = 230 million comparison steps, against roughly 10 million for the
partition. Both are small next to the n × d = 3.84 billion multiply-adds of the product itself,
so the product dominates the cost either way.

### Reading the real results

**Three example queries (step 3).** For the question about returning an unworn jacket, the top
passage is the down jacket care guide's *Storage* section (0.525), not the returns policy. The
second result, from `faq.html` (0.471), quotes the 60-day rule word for word, yet it is not
marked as relevant because the golden question lists only `returns-policy.md` as its source. The
SEV2 question finds the incident runbook first (0.589), and the holiday-plus-Germany question,
which needs two documents, finds both in its top 2.

**Quality on 36 answerable questions (step 4):**

| metric | value | as a count |
|---|---|---|
| recall@1 | 0.556 | 20 of 36 |
| recall@5 | 0.917 | 33 of 36 |
| MRR | 0.719 | |

| question type | n | recall@1 | recall@5 | MRR |
|---|---|---|---|---|
| conflict | 3 | 1.00 | 1.00 | 1.00 |
| lookup | 22 | 0.41 | 0.91 | 0.64 |
| multi_doc | 6 | 0.67 | 1.00 | 0.79 |
| table | 5 | 0.80 | 0.80 | 0.81 |

How to read this: if the RAG system passes the top 5 passages to the model, the answer's document
is in the context for 33 of 36 questions. If it passed only the top passage, just 20 of 36.

**Why lookup questions are worst at recall@1 (9 of 22).** Lookup questions ask for one fact from
one document, phrased the way a customer would ask it. The corpus contains several documents that
use the same words about different things. The jacket care guide talks about jackets and time;
the shipping policy talks about how long things take; the FAQ repeats policy text. Embeddings
measure topic and wording overlap, so a distractor that shares the query's nouns can outrank the
document that holds the rule. Most of these misses are near-misses: recall@5 for lookup is 0.91
(20 of 22), so the right document is usually at position 2 to 5. That is exactly the gap that
re-ranking (a later module) and hybrid keyword search (05.05) are built to close. Part of the
measured gap is also the golden set itself: when the FAQ answers correctly but is not listed as
a source, it counts as a miss.

Multi-document questions score well at recall@5 because the hit-rate form needs only one of their
two documents. Conflict questions (3 of them) are too few to conclude anything from their perfect
score.

### Cost: O(n·d) in practice

Step 5 timed one search on this corpus at 0.014 ms, then on random unit vectors of the same
dimension (the cost of a product does not depend on the values):

| vectors | multiply-adds per query | ms per query | MiB |
|---|---|---|---|
| 1,000 | 384,000 | 0.042 | 1.5 |
| 10,000 | 3,840,000 | 0.247 | 14.6 |
| 50,000 | 19,200,000 | 2.800 | 73.2 |

The trend is linear, with two honest wrinkles. Going from 1,000 to 10,000 vectors took 5.9x
longer, not 10x, because at the small end a fixed per-call overhead (Python, NumPy dispatch, the
top-k step) is a large share of 0.042 ms. Going from 10,000 to 50,000 (5x the vectors) took 11.3x
longer. The likely reason is memory: a 14.6 MiB matrix can stay largely in the CPU's caches
between queries, while a 73.2 MiB one has to be streamed from main RAM on every query, so speed
becomes limited by memory bandwidth instead of arithmetic. At the 50,000 row's rate (73.2 MiB in
2.8 ms), one million 384-d vectors (1.43 GiB) would take roughly 56 ms per query on one CPU, and
ten million roughly half a second. That is where approximate indexes (05.03) take over.

### "No good answer": thresholds and score overlap

Search always returns *something*. For a question nothing in the corpus answers, the nearest
passage still exists and still has a score. A RAG system that passes it to the model invites a
confident wrong answer. A common idea is a **similarity threshold**: if the top-1 score is below
some value, reply "I don't know".

Step 6 tests whether that can work here:

| questions | n | mean top-1 | min | max |
|---|---|---|---|---|
| answerable | 36 | 0.566 | 0.324 | 0.745 |
| unanswerable | 4 | 0.482 | 0.389 | 0.600 |

The ranges overlap. The weakest answerable question scores 0.324, lower than every unanswerable
one; the strongest unanswerable question scores 0.600, higher than many answerable ones. That
0.600 comes from "When is the three-person version of the Ridgeline tent coming?", which matches
the two-person Ridgeline spec sheet very well on topic, even though the spec sheet cannot answer
it. To reject all four unanswerable questions, the threshold has to sit above 0.600, and then 22
of the 36 answerable questions (61%) are rejected too. Lower the threshold and some unanswerable
questions get through.

So a fixed threshold is a trade-off between refusing good questions and answering bad ones, and
it must be tuned on labeled data, per model and per corpus (03.02 showed scores are not
calibrated). In practice teams combine a loose threshold with other signals: a re-ranker's score,
the LLM itself being instructed to say when the context does not contain the answer (Module 06),
and evaluation of the final answers.

### What a good golden set looks like

A **golden set** is a list of questions with known correct sources (and often answers). The one
in `data/company-docs/golden_qa.jsonl` has 40 questions: 36 answerable, split into lookup,
multi-document, table, and conflict types, and 4 unanswerable. Good golden sets share these
traits:

- **Real phrasing.** Questions worded the way users ask, not copied from the documents. Copying makes every model look good.
- **Coverage by type.** Lookups, multi-document questions, table facts, and conflicting sources fail differently. A per-type breakdown (as in step 4) shows where.
- **Unanswerable questions.** Without them you cannot measure refusals or tune a threshold.
- **Complete labels.** List every document that answers the question. The FAQ example above shows how a missing label turns a correct retrieval into a recorded miss.
- **Enough questions per slice.** With 3 conflict questions, one question dropping out of first place moves recall@1 by 0.33. Dozens per type give stable numbers; hundreds are better.
- **Versioned and frozen.** Treat it like a test fixture: change it deliberately, and compare runs only on the same version.

### Why it is designed this way

- **Why exact search first?** It is the ground truth. Every approximate index in 05.03 is measured against it, and below roughly a hundred thousand vectors it is often fast enough on its own.
- **Why normalize once and use the dot product?** Normalizing at write time makes the per-query work one matrix product, which NumPy hands to optimized linear-algebra routines that use every CPU core's vector instructions.
- **Why document-level relevance?** Passage boundaries change whenever chunking changes (06.02). Labeling by document keeps the golden set valid across chunking experiments, at the cost of counting any passage from the right document as a hit.
- **Why both recall@k and MRR?** recall@k says whether the answer reaches the model; MRR says how high. A change that moves answers from rank 4 to rank 1 leaves recall@5 unchanged and raises MRR.

### Variants and related ideas

- **Precision@k**: the share of the top k that are relevant. Useful when the model is distracted by irrelevant context.
- **nDCG** (normalized discounted cumulative gain): like MRR but handles graded relevance (very relevant, somewhat relevant) and several relevant results.
- **Batch queries**: stack Q query vectors into a (Q, d) matrix and compute M @ Qᵀ, a (n, Q) score table, in one call. Throughput improves because the passage matrix is read once for all queries.
- **Maximal marginal relevance (MMR)**: re-ranks the top results to reduce near-duplicates, such as an FAQ passage that repeats the policy.
- **Hybrid search** (05.05) adds keyword scoring for exact terms such as order numbers.

### Failure modes and limits

- **Lexical distractors.** Passages that share the query's nouns but not its intent rank high. Recognise it by top results from the wrong document that "sound right". Mitigate with re-ranking and hybrid search.
- **Always returns k results.** Search has no notion of "nothing relevant". Recognise it by confident answers to unanswerable questions.
- **Overlapping score ranges.** A single threshold cannot separate answerable from unanswerable here. Tune on labeled data and combine signals.
- **Linear cost.** At millions of vectors, a single CPU query takes tens of milliseconds or more. Recognise it by latency that grows with each data load.
- **Small or mislabeled golden sets.** Metrics move by large steps and can blame retrieval for labeling gaps.

### Check your understanding

1. A query has scores [0.2, 0.9, 0.5, 0.7] against four passages. What does top-2 return, and what is the reciprocal rank if only passage index 2 is relevant?

<details><summary>Answer</summary>

Ranking by score: index 1 (0.9), index 3 (0.7), index 2 (0.5), index 0 (0.2). Top-2 returns [1, 3]. Index 2 is at position 3, so the reciprocal rank is 1/3 = 0.333.

</details>

2. Four questions have their first relevant result at positions 1, 2, 1, and "not found". Compute recall@1, recall@5, and MRR.

<details><summary>Answer</summary>

recall@1 = 2/4 = 0.5. recall@5 = 3/4 = 0.75. MRR = (1 + 0.5 + 1 + 0) / 4 = 2.5 / 4 = 0.625.

</details>

3. How many multiply-adds does one query take on 2,000,000 vectors of 768 dimensions, and what happens to that number if you halve the dimension?

<details><summary>Answer</summary>

2,000,000 × 768 = 1,536,000,000 multiply-adds. Halving d to 384 halves it to 768,000,000, because the cost is O(n·d).

</details>

4. Why would a threshold of 0.600 on the top-1 score reject 22 of the 36 answerable questions?

<details><summary>Answer</summary>

The answerable questions' top-1 scores range from 0.324 to 0.745, and 22 of them are at or below 0.600, the best unanswerable score. Answerable and unanswerable scores overlap, so any threshold high enough to reject all unanswerable questions also rejects many good ones.

</details>

5. Why did `faq.html` count as a miss for the jacket question even though it contains the right rule?

<details><summary>Answer</summary>

Relevance is judged against the golden question's `source_docs`, which lists only `returns-policy.md`. The FAQ duplicates the policy text, but because it is not labeled, the metric treats it as irrelevant. That is a golden-set labeling gap, not a retrieval error.

</details>

## Code Walkthrough

- `embed_normalized()` embeds texts and divides each row by its length, so `matrix @ query` is cosine similarity.
- `search()` computes `scores = matrix @ query`, then `np.argpartition` plus a small `argsort` for the top k.
- `recall_at_k()` is the hit-rate form: `any(doc in rel for doc in docs[:k])` per question, averaged. `mrr()` finds the first relevant rank with `next(...)` and averages `1 / rank`.
- Step 2 splits the 40 golden questions into answerable and unanswerable by `type`.
- Step 4 groups questions by type with a `defaultdict(list)` and reports metrics per group.
- `ms_per_query()` takes the median of many timed searches, so one slow outlier does not distort the number.
- Step 6 compares top-1 scores of the two groups and counts how many answerable questions fall at or below the best unanswerable score.

## Run It

```bash
uv run python modules/05-embeddings-vector-search/02-brute-force-search/main.py
```

Output (captured in CI on a 4-core CPU; trimmed, your timings will differ):

```text
[Step 1] Build the passage matrix
------------------------------------------------------------------------
  matrix shape (n, d)          (332, 384)
  dtype / memory               float32 / 509,952 bytes
  embedding time               5055 ms

[Step 2] Embed the golden questions
------------------------------------------------------------------------
  questions                    40
  answerable / unanswerable    36 / 4

[Step 3] Three example queries, top 3 passages (* = from a source document)
------------------------------------------------------------------------

  Q: I bought a jacket online and never wore it, tags still on. How long do I have to send it back?
  expected source: returns-policy.md
  doc                           section                   score  text
  ----------------------------  ------------------------  -----  --------------------------------------------------------------------------------
   care-guide-down-jacket.md    Storage                   0.525  Store the jacket uncompressed, on a wide hanger or loosely folded on a shelf. Do
   faq.html                     How long do I have to re  0.471  Unused items in their original condition can be returned within 60 days of deliv
   shipping-policy-domestic.md  Late, lost, and damaged   0.453  If tracking has not updated for 5 business days, contact Customer Support. Packa
...

[Step 4] Retrieval quality on the answerable golden questions
------------------------------------------------------------------------
  recall@1                     0.556
  recall@5                     0.917
  MRR                          0.719
  question type  n   recall@1  recall@5  MRR
  -------------  --  --------  --------  ----
  conflict       3   1.00      1.00      1.00
  lookup         22  0.41      0.91      0.64
  multi_doc      6   0.67      1.00      0.79
  table          5   0.80      0.80      0.81

[Step 5] Cost per query: O(n·d)
------------------------------------------------------------------------
  this corpus (n=332, d=384)   0.014 ms per query
  vectors  multiply-adds per query  ms per query  MiB
  -------  -----------------------  ------------  ----
  1,000    384,000                  0.042         1.5
  10,000   3,840,000                0.247         14.6
  50,000   19,200,000               2.800         73.2
  10x the vectors -> ~10x the time. Past a few million vectors, use an ANN index (05.03).

[Step 6] Top-1 scores: answerable vs unanswerable questions
------------------------------------------------------------------------
  questions     n   mean top-1  min    max
  ------------  --  ----------  -----  -----
  answerable    36  0.566       0.324  0.745
  unanswerable  4   0.482       0.389  0.600
  unanswerable question                                 top-1 doc                          score
  ----------------------------------------------------  ---------------------------------  -----
  Do you give a discount to college students?           loyalty-program-terms.md           0.389
  How many weeks of paid parental leave do employees g  hr-pto-policy.md                   0.523
  When is the three-person version of the Ridgeline te  spec-sheet-ridgeline-2p-tent.html  0.600
  Can I bring my dog with me when I shop at the Junipe  store-hours-locations.html         0.415
  threshold candidate          0.600 (best unanswerable score)
  answerable at or below it    22 of 36 would be rejected
  Scores overlap: a threshold trades refusals of good questions for fewer bad answers.
```

## Experiment

1. Change `TOP_K` to 3 and 10. How does recall@k move, and which question types gain the most?
2. Add `faq.html` to the `source_docs` of the first golden question (in a copy of the file) and rerun. How much do recall@1 and MRR change from fixing one label?
3. Set `GENAI_EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2` and compare recall@1 for lookup questions.
4. Add 200,000 to `SCALING_SIZES` and check whether time per query keeps growing linearly or jumps when the matrix outgrows the CPU cache.
5. Pick a threshold of 0.45 and count by hand from the step 6 tables how many unanswerable questions it lets through.

## Exercises

Open `exercises.py`.

1. **Easy:** `top_k_indices(scores, k)` with `np.argpartition`, best first, handling k ≥ n and k ≤ 0.
2. **Medium:** `recall_at_k()` in the fraction form (each relevant document counted once) and `reciprocal_rank()`.
3. **Hard:** `VectorIndex`, an in-memory cosine index with `add`, `search`, `remove`, and input validation.

```bash
uv run pytest modules/05-embeddings-vector-search/02-brute-force-search --target=exercises
```

## Common Pitfalls

- **Searching unnormalized vectors with a dot product.** Long vectors win. Normalize both the matrix and the query.
- **Using `np.argsort` on millions of scores per query.** It works, but does O(n log n) work for k results. Use `argpartition`.
- **Reporting one recall number.** A single average hides that lookups fail at recall@1 while conflicts look perfect. Break it down by question type.
- **Mixing the two recall definitions.** Hit-rate recall and fraction recall differ on multi-document questions. Say which one you report.
- **Trusting a threshold from another model or corpus.** Scores are not calibrated. Tune on your own labeled questions.
- **Writing golden questions by copying sentences from the documents.** Every method scores near-perfectly and the set stops telling you anything.
- **Forgetting the matrix rebuild.** Adding a document means appending a row; editing one means replacing its row. Stale rows return stale text.

## Industry Reality Check

- **Established:** exact search for corpora up to about a hundred thousand vectors, recall@k and MRR on a golden set, and per-type breakdowns in retrieval reports.
- **Emerging:** LLM-generated golden questions reviewed by humans, which make larger golden sets cheap to build.
- **Likely hype:** "set the similarity threshold to 0.8 and the bot will never hallucinate." Here every unanswerable top-1 score (0.389 to 0.600) falls inside the answerable range (0.324 to 0.745); no single number separates them.

## Key Takeaways

- Exact semantic search is `matrix @ query` plus a top-k selection; cost is O(n·d) per query.
- recall@k asks whether the answer is in the top k; MRR also rewards ranking it first.
- Here recall@5 was 0.917 but recall@1 only 0.556, with lookups worst because of similar-wording distractors.
- Answerable and unanswerable top-1 scores overlap, so a threshold at 0.600 would reject 22 of 36 good questions.
- A golden set is a test suite for retrieval: real phrasing, complete labels, unanswerable cases, versioned.

## Go Deeper

- 🛠 **Sentence Transformers documentation**, SBERT.net (Intermediate). The semantic search and retrieve-and-re-rank sections show the same matrix-product search and what comes after it. [sbert.net](https://www.sbert.net/)
- 📄 **MTEB: Massive Text Embedding Benchmark**, Muennighoff et al., 2022 (Intermediate). How retrieval quality is measured across many datasets with ranking metrics like the ones in this lesson. [arxiv.org](https://arxiv.org/abs/2210.07316)
- 📄 **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks**, Reimers and Gurevych, 2019 (Advanced). Why comparing precomputed sentence vectors makes search over thousands of sentences fast. [arxiv.org](https://arxiv.org/abs/1908.10084)

## Next

[05.03 — Approximate Nearest Neighbor Search](../03-approximate-nearest-neighbor/README.md)
