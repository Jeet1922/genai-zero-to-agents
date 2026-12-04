# 06.04 — Re-ranking with a Cross-Encoder
> Prerequisites: [06.03](../03-document-loading/README.md) | Time: 1 h | Requires: local
> Library versions: sentence-transformers 6.3.0, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Explain the difference between a bi-encoder and a cross-encoder, and why one is fast enough to search a whole corpus while the other is more accurate.
2. Build a two-stage retriever: a dense index proposes 20 candidates, a re-ranker reorders them.
3. Compute the cost of re-ranking (pairs scored per query × time per pair) and the ceiling that stage 1 sets.
4. Measure recall@1, recall@3, and MRR before and after re-ranking, and read the per-question gains and losses honestly.
5. Decide when re-ranking is not worth it.

## Connecting to What You Know

You know this pattern from database query plans and from hiring pipelines. A query planner uses
a cheap index scan to narrow millions of rows to a few hundred, then applies the expensive
filter or join only to those. A recruiter skims a thousand CVs for keywords in an afternoon,
then the hiring team spends an hour each with the best 20. Retrieval works the same way. The
dense index from Module 05 is the index scan: it compares one vector against precomputed
vectors in milliseconds. A **re-ranker** is the expensive filter: a model that reads the
question and one candidate passage together and scores how well that passage answers it.
05.05 ended by saying a re-ranker usually follows fusion. This lesson builds that stage.

## The Big Idea (Plain English)

Imagine a library with a card catalogue. Each book has one summary card, written before anyone
asked anything. When you ask a question, the librarian compares your question with the cards
and pulls the 20 books whose cards look closest. That is fast because the cards already exist,
but a card is a summary: it cannot know which detail of the book your question cares about.
"Can I get the difference back if my pack went on sale?" and "Price adjustments are not
available for clearance items" look similar on a card, though one asks about a refund and the
other lists exceptions.

Now a specialist takes those 20 books and, for each one, reads your question and the relevant
page side by side. They notice that "the difference back" matches "refund the difference" on one
page, and that another page talks about prices but answers a different question. They put the
20 books in a new order. This is slow: the specialist must read every page with your question
in mind, and nothing can be prepared in advance, because they do not know the question until
you ask it. So the specialist only ever sees the librarian's 20, never the whole library.

That is two-stage retrieval. The librarian is the **bi-encoder**: it encodes question and
passage separately, so passage "cards" can be computed once. The specialist is the
**cross-encoder**: it encodes question and passage together, which is more accurate and
cannot be precomputed.

Where the analogy breaks down: the specialist is not an expert in your company. The
cross-encoder used here was trained on web search queries and passages, not on outdoor gear
policies, so it can be confidently wrong in a domain it has not seen, and the run shows it
pushing the right passage down on 5 of 36 questions. Also, the specialist cannot rescue a book
the librarian did not pull: if the answer is not in the 20 candidates, re-ranking cannot find it.

## Where You've Seen This

- **Web search engines** have used multi-stage ranking for a long time: a cheap first pass over the index, then increasingly expensive models over fewer results.
- **E-commerce search** retrieves a few hundred products, then re-ranks with a model that considers the query, the product text, and signals such as popularity.
- **RAG products and APIs** commonly offer a "rerank" endpoint or setting that takes a query and a list of passages and returns them reordered.
- **Recommendation feeds** use the same candidate-generation then ranking split, with user features instead of a query.

## How It Actually Works

### The problem: the first result is often wrong even when the right one is close

Stage 1 is the dense index from 05.02 over the 332 passages from `split_passages()`. Step 5 of
the run measures it on the 36 answerable golden questions: a passage from a source document is
at rank 1 for 56% of them (20 of 36), but it is somewhere in the top 20 for 97% (35 of 36). The
right passage is usually retrieved; it is just not first. Two examples from step 7:

- **q14:** "I just checked out and picked the wrong size. Can I fix it myself?" Stage 1 ranks the sizing guide first, because the question is full of size words. The first passage from the right document, the order changes policy, is at rank 19.
- **q01:** "I bought a jacket online and never wore it, tags still on. How long do I have to send it back?" Stage 1 ranks a jacket care passage first ("Store the jacket uncompressed..."), because the question mentions a jacket. The returns policy is at rank 7. 06.01's RAG prompt, which took only the top 4 chunks, missed it for the same reason.

In a RAG pipeline only the top few passages reach the prompt. Moving the right passage from
rank 7 to rank 1 is the difference between a grounded answer and a guess.

### Intuition, built step by step

**Step 1: why stage 1 blurs details.** A bi-encoder turns each passage into one vector of 384
numbers before any question exists. Everything the passage says is averaged into that vector
(06.02 showed how mixing topics dilutes it). The question is also squeezed into one vector, on
its own. The comparison is one dot product. The model never sees which words of the question
line up with which words of the passage.

**Step 2: let the model read both at once.** Concatenate the question and the passage into a
single input, `[CLS] question [SEP] passage [SEP]`, and run it through a transformer. In every
layer, attention (03.04, 03.05) lets each question token look at each passage token and vice versa. The
model can now notice that "difference back" in the question corresponds to "refund the
difference" in the passage, or that a passage lists exceptions rather than the rule. A small
output layer turns the final `[CLS]` vector into one number: the relevance score.

**Step 3: pay for it only where it matters.** That joint reading has to be redone for every
(question, passage) pair, at query time. So run it only on the candidates stage 1 returned.

```mermaid
flowchart TB
    subgraph "Bi-encoder (stage 1)"
        Q1["question"] --> EQ["encoder"] --> VQ["vector q (384)"]
        P1["passage"] --> EP["encoder<br/>(run once, offline)"] --> VP["vector p (384)"]
        VQ --> COS["cosine(q, p)"]
        VP --> COS
    end
    subgraph "Cross-encoder (stage 2)"
        PAIR["[CLS] question [SEP] passage [SEP]"] --> T["transformer layers<br/>question and passage tokens<br/>attend to each other"]
        T --> S["one relevance score (logit)"]
    end
```

*What to notice:* in the bi-encoder the question and passage meet only at the final dot
product; in the cross-encoder they meet in every layer, which is why nothing can be computed
before the question arrives.

### Precise definition

**Bi-encoder score.** For an encoder E that maps text to a unit-length vector of d = 384
numbers:

s_bi(q, p) = E(q) · E(p)

E(p) is computed for all N passages at indexing time and stored as an (N, 384) matrix. At query
time, one call to E(q) plus one matrix-vector product gives all N scores. This lesson's index
build took 5,005 ms once; a query took 9.3 ms on average.

**Cross-encoder score.** For a transformer T that reads the concatenated pair and returns the
final vector at the `[CLS]` position, and a learned weight vector w and bias b:

s_cross(q, p) = w · T([CLS] q [SEP] p [SEP])_CLS + b

- The output is a **logit**, an unbounded real number: higher means more relevant. Only the order matters. If you want a number between 0 and 1, apply the **sigmoid** σ(x) = 1 / (1 + e^(−x)).
- The model used here is `cross-encoder/ms-marco-MiniLM-L6-v2`: 6 transformer layers, about 90 MB, trained on MS MARCO, a large dataset of web search queries paired with passages people judged relevant.

**Two-stage retrieval.** Given a question q:

1. Stage 1: C = top K passages by s_bi, with K = 20 (`K_CANDIDATES`).
2. Stage 2: score every p in C with s_cross(q, p), in one batched `model.predict(pairs)` call.
3. Sort C by the new scores, highest first. Ties keep the stage 1 order (Python's `sorted` is stable).

The **ceiling** is recall@K of stage 1: the share of questions with at least one right passage
anywhere in the K candidates. Stage 2 only reorders; it can never exceed the ceiling. Here the
ceiling is 97%.

### Worked example by hand: re-ranking 4 candidates

A question has one relevant passage, C. Stage 1 returns four candidates:

| candidate | stage 1 cosine | stage 1 rank | cross-encoder logit | σ(logit) | new rank |
|---|---|---|---|---|---|
| A | 0.62 | 1 | −1.2 | 1 / (1 + e^1.2) = 0.231 | 2 |
| B | 0.58 | 2 | −3.0 | 1 / (1 + e^3.0) = 0.047 | 3 |
| C (relevant) | 0.55 | 3 | 4.1 | 1 / (1 + e^−4.1) = 0.984 | 1 |
| D | 0.40 | 4 | −5.0 | 1 / (1 + e^5.0) = 0.007 | 4 |

Sorted by logit: C (4.1), A (−1.2), B (−3.0), D (−5.0). Before re-ranking, the first relevant
passage is at rank 3: recall@1 = 0, recall@3 = 1, reciprocal rank = 1/3 = 0.333. After: rank 1,
recall@1 = 1, recall@3 = 1, reciprocal rank = 1.0. Recall@3 did not change, because C was
already in the top 3; only its position improved. That is why re-ranking shows up most in
recall@1 and MRR.

Now the real run. Step 3 re-ranks the 20 candidates for q09, "My pack went on sale a week after
I bought it. Can I get the difference back?" The right document is
`price-adjustment-policy.md`. The top 4 after re-ranking:

| new rank | old rank | passage | logit | σ(logit) |
|---|---|---|---|---|
| 1 | 1 | `faq.html#73` "If our price drops within 14 days of your p..." | 2.56 | 0.928 |
| 2 | 3 | `price-adjustment-policy.md#198` "A customer buys a Summit 45L Pack for $219..." | −2.20 | 0.100 |
| 3 | 6 | `price-adjustment-policy.md#193` "If Harbor & Pine lowers the price o..." | −3.62 | 0.026 |
| 4 | 14 | `returns-policy.md#230` "Some items are final sale and canno..." | −4.43 | 0.012 |

Stage 1's rank 2 was `price-adjustment-policy.md#195`, "Price adjustments are not available
for: ...", the list of exclusions. The cross-encoder dropped it out of the top 5 and moved up the
worked example about a pack bought for $219 (rank 3 → 2) and the rule itself (rank 6 → 3). That
is the joint reading at work: an exclusions list shares the topic but does not answer "can I get
the difference back?". For the metrics, though, nothing changed on this question: the first
passage from the right document was at rank 2 before and after, so its reciprocal rank stayed
0.5. The FAQ passage at rank 1 states the same 14-day rule, but the golden label lists only the
policy document, so it does not count. The returns passage that rose from 14 to 4 is about
final-sale items, a near miss.

### The no-model baseline: dense score plus word overlap

Before reaching for a model, the lesson tries a re-ranker with nothing hidden:

new score = cosine + 0.1 × overlap

where **overlap** is the share of the question's **content words** (lowercase words minus a
stopword list) that also appear in the passage, including its section heading. For q09 the
content words are back, bought, difference, pack, sale, week, went (7 words):

| passage | cosine | words found | overlap | new score |
|---|---|---|---|---|
| `faq.html#73` | 0.538 | bought, difference | 2/7 = 0.29 | 0.538 + 0.029 = 0.566 |
| `price-adjustment-policy.md#195` | 0.486 | bought, sale | 2/7 = 0.29 | 0.486 + 0.029 = 0.515 |
| `price-adjustment-policy.md#198` | 0.474 | difference, pack, sale | 3/7 = 0.43 | 0.474 + 0.043 = 0.516 |

Passage #198 overtakes #195 by 0.001 (the printed cosines are rounded; the run's unrounded
values give 0.516 against 0.515). Both are from the same document, so document-level metrics
cannot see the swap. Over all 36 questions this re-ranker changed nothing measurable: recall@1
56%, recall@3 83%, MRR 0.718, identical to stage 1. The bonus is at most 0.1, so it can only
close cosine gaps smaller than 0.1, and on this run it never changed which document came
first. A larger weight lets word counts outvote meaning, which may help or hurt (Experiment 2
measures it). The baseline is still useful: it costs 0.4 ms and shows that the gain below comes
from the model, not from the two-stage structure.

### Reading the real results

Step 5, on the 36 answerable golden questions:

| method | recall@1 | recall@3 | MRR@20 |
|---|---|---|---|
| dense only (stage 1) | 56% (20) | 83% (30) | 0.718 |
| dense + word overlap | 56% (20) | 83% (30) | 0.718 |
| dense + cross-encoder | 72% (26) | 92% (33) | 0.820 |
| ceiling (recall@20) | 97% (35) | | |

- **The cross-encoder put a right passage first on 6 more questions** (20 → 26) and into the top 3 on 3 more (30 → 33). MRR rose by 0.102.
- **It is not uniformly better.** Step 7 counts where the first right passage moved: up on 8 questions, down on 5, unchanged on 23 (including the one question with no right passage in the 20 at all). The largest gains were q14 (rank 19 → 1) and q01 (rank 7 → 1). The losses are the domain gap: a model trained on web search judges some policy passages differently than the golden labels do.
- **The ceiling caps everything.** Even a perfect re-ranker would reach 97% recall@1 here, not 100%. One question's right document is not in stage 1's top 20.
- **Thirty-six questions is a small sample.** A gain of 6 questions is large enough to take seriously; a difference of one or two questions would not be.

### Cost: pairs scored per query × time per pair

Step 6 timed each stage per query on a 4-core CPU:

| stage | mean ms | median ms | max ms |
|---|---|---|---|
| stage 1: embed query + search 332 passages | 9.3 | 9.1 | 11.0 |
| stage 2: word overlap | 0.4 | 0.4 | 0.6 |
| stage 2: cross-encoder, 20 pairs | 593.3 | 524.5 | 1018.2 |

The cross-encoder scored 720 pairs over the evaluation (20 per question × 36). Per pair that is
593.3 / 20 ≈ 30 ms in a batch. The cost model:

stage 2 time ≈ K × t_pair

- **K:** candidates per query (20 here). **t_pair:** time to score one (question, passage) pair, which grows with the pair's length in tokens.

From that, estimated on this machine (not measured): K = 100 would cost about 100 × 30 ms ≈ 3 s
per query, and scoring all 332 passages with the cross-encoder, skipping stage 1, about 332 ×
30 ms ≈ 10 s per query. Stage 1's cost barely grows with corpus size (a matrix-vector product
over N rows, 05.02); stage 2's grows with K, regardless of corpus size. That is the whole
argument for two stages: stage 1 is cheap per passage and must be, because it touches every
passage; stage 2 is expensive per passage and can be, because it touches only K. A GPU makes
t_pair much smaller and the trade-off moves toward larger K.

```mermaid
sequenceDiagram
    participant A as Application
    participant B as Bi-encoder + index
    participant C as Cross-encoder
    A->>B: embed question, cosine over 332 passages
    B-->>A: top 20 candidates (about 9 ms)
    A->>C: predict 20 (question, passage) pairs in one batch
    C-->>A: 20 logits (about 590 ms on CPU)
    A->>A: sort by logit, keep the top 3 to 5 for the prompt
```

*What to notice:* stage 2 takes about 60 times longer than stage 1 while looking at 6% of the
passages; on a CPU it is the most expensive step before the LLM call.

### Why it is designed this way

- **Why not use the cross-encoder for everything?** It cannot be precomputed: about 10 s per query here for 332 passages, and linear in corpus size. With a million passages it is impossible.
- **Why not make the bi-encoder more accurate instead?** Bigger embedding models help, but the bottleneck is structural: one vector per passage, computed without the question. Joint attention sees interactions a single dot product cannot.
- **Why K = 20?** It is a balance: the ceiling at 20 is already 97% here, and each extra candidate adds about 30 ms. Measure recall@K for several K to choose (Experiment 1).
- **Why include the section heading in the pair?** "Price matching: ..." tells the model what the passage is about even when the body text does not say it, the same reason as 06.02's breadcrumbs.

### Variants and related ideas

- **Hybrid stage 1:** feed the re-ranker the RRF-fused candidates from 05.05; fusion raised recall@5 there, and a re-ranker benefits most from a high ceiling.
- **Late interaction** (the ColBERT family): store one vector per passage token instead of one per passage, and compare token by token at query time. Accuracy between the two encoders, with precomputable passage vectors at a large storage cost.
- **LLM re-rankers:** ask a chat model to score or order the candidates. More flexible, much slower and costlier per pair.
- **Hosted re-ranking APIs** that take a query and passages and return scores, with the same interface as `model.predict`.
- **Score thresholds:** a low top logit can trigger "I don't know" before the LLM is called, which addresses 06.01's invented student discount. The threshold needs calibrating on your data.

### Failure modes and limits

- **Stage 1 misses:** the ceiling. If recall@K is low, fix retrieval (hybrid search, query rewriting in 06.05) before adding a re-ranker.
- **Domain mismatch:** a re-ranker trained on web search can move right passages down, as it did on 5 questions here. Fine-tuning on your own labeled pairs (Module 13) or choosing a model trained on similar text helps.
- **Latency budgets:** 590 ms per query on CPU may be too slow for type-ahead search, and acceptable for a chat answer that already takes seconds.
- **Long passages are truncated:** the cross-encoder reads a limited number of tokens per pair, so a long chunk's end is ignored, as with embeddings.
- **When it does not help:** stage 1 is already near the ceiling at rank 1; you pass most of the K candidates to the LLM anyway; or the queries are exact-code lookups where keyword search already ranks the right passage first.

### Check your understanding

1. Stage 1 returns 50 candidates and each pair takes 25 ms. What is the stage 2 time per query, and how many pairs are scored for 200 queries?

<details><summary>Answer</summary>

50 × 25 ms = 1,250 ms per query. 200 × 50 = 10,000 pairs.

</details>

2. Why can a bi-encoder's passage vectors be computed offline but a cross-encoder's scores cannot?

<details><summary>Answer</summary>

A bi-encoder encodes each passage on its own, so its vector does not depend on the question. A cross-encoder's score comes from reading the question and passage together, so it exists only once the question is known.

</details>

3. Stage 1 ranks the first relevant passage at 4. After re-ranking it is at 2. What happens to recall@1, recall@3, and the reciprocal rank?

<details><summary>Answer</summary>

recall@1 stays 0 (not first). recall@3 goes from 0 to 1. The reciprocal rank goes from 1/4 = 0.25 to 1/2 = 0.5.

</details>

4. In this run, recall@20 of stage 1 was 97%. Could any re-ranker reach 100% recall@1 on these 36 questions?

<details><summary>Answer</summary>

No. One question has no right passage among the 20 candidates, and re-ranking only reorders candidates. The best possible recall@1 is 35/36 = 97%.

</details>

5. The word-overlap re-ranker changed no metric. Give two reasons from the lesson.

<details><summary>Answer</summary>

Its bonus is at most 0.1, smaller than the typical cosine gap between a wrong first passage and the right one, so it rarely reorders across documents. And when it did reorder (#198 over #195 for q09), both passages were from the same document, which document-level metrics cannot see.

</details>

## Code Walkthrough

- **Constants:** `CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"`, `K_CANDIDATES = 20`, `OVERLAP_WEIGHT = 0.1`, and a `STOPWORDS` frozenset.
- **`CrossEncoderLike`:** a `Protocol` with one method, `predict(pairs)`. The real `CrossEncoder` satisfies it, and so does the test fake, so `main()` can run without downloading a model (dependency injection by structural typing).
- **`content_words()`, `overlap_fraction()`, `overlap_scores()`:** the no-model re-ranker.
- **`passage_text()`:** `"<section>: <text>"`, what both re-rankers read.
- **`cross_encoder_scorer(model)`:** returns a `score(query, hits)` function that builds all 20 pairs and calls `model.predict(pairs)` once.
- **`rerank(hits, scores)`:** a stable sort by descending score, with a length check.
- **`load_cross_encoder()`:** imports `sentence_transformers.CrossEncoder` lazily and turns a download failure into a `SetupError` with a fix.
- **`first_relevant_rank()` and `evaluate()`:** recall@1, recall@3, and MRR over the first relevant rank per question.
- **`main()`:** a warm-up `predict` call keeps one-time initialisation out of the timings; steps 5 and 6 time stage 1 and each stage 2 separately with `time.perf_counter()`.

## Run It

```bash
uv run python modules/06-rag/04-reranking/main.py
```

The first run downloads the cross-encoder (about 90 MB) to the Hugging Face cache.

Output (captured in CI with all-MiniLM-L6-v2 and cross-encoder/ms-marco-MiniLM-L6-v2 on a
4-core CPU, in the run that used Ollama qwen2.5:1.5b, a smaller model than the course default
qwen2.5:3b, for the other lessons; this lesson calls no chat model; trimmed, `...` marks
dropped lines; your timings will differ):

```text
[Step 1] Stage 1: a dense index that returns the top 20 candidates
------------------------------------------------------------------------
  passages                     332
  embedder                     sentence-transformers/all-MiniLM-L6-v2
  index build                  5005 ms (once, offline)

[Step 2] Stage 2: load the cross-encoder
------------------------------------------------------------------------
  re-ranker                    cross-encoder/ms-marco-MiniLM-L6-v2
  load time                    1385 ms

[Step 3] One question, both stages: "My pack went on sale a week after I bought it. Can I get the difference back?"
------------------------------------------------------------------------
  Right answer lives in: price-adjustment-policy.md

  Stage 1 (cosine similarity, top 5 of 20):
  rank  passage id                      cosine  text
  ----  ------------------------------  ------  ----------------------------------------------
  1     faq.html#73                     0.538   If our price drops within 14 days of your p...
  2     price-adjustment-policy.md#195  0.486   Price adjustments are not available for: - ...
  3     price-adjustment-policy.md#198  0.474   A customer buys a Summit 45L Pack for $219 ...
  4     holiday-returns-2026.md#100     0.455   - The Trail Tested promise for used gear st...
  5     returns-policy.md#234           0.417   Exchanges for a different size or color of ...

  Stage 2 (cross-encoder score on the same 20, top 5):
  new rank  old rank  passage id                      CE score  text
  --------  --------  ------------------------------  --------  --------------------------------------
  1         1         faq.html#73                     2.56      If our price drops within 14 days o...
  2         3         price-adjustment-policy.md#198  -2.20     A customer buys a Summit 45L Pack f...
  3         6         price-adjustment-policy.md#193  -3.62     If Harbor & Pine lowers the price o...
  4         14        returns-policy.md#230           -4.43     Some items are final sale and canno...
  5         9         holiday-returns-2026.md#105     -4.48     - A customer buys a Basecamp Down J...
  CE scores are relevance logits (higher = more relevant); only their order matters.

[Step 4] A re-ranker from scratch: dense score + 0.1 x word overlap
------------------------------------------------------------------------
  question content words       ['back', 'bought', 'difference', 'pack', 'sale', 'week', 'went']
  passage id                      dense  overlap  new score  words found
  ------------------------------  -----  -------  ---------  ----------------------
  faq.html#73                     0.538  0.29     0.566      bought, difference
  price-adjustment-policy.md#195  0.486  0.29     0.515      bought, sale
  price-adjustment-policy.md#198  0.474  0.43     0.516      difference, pack, sale
  The bonus is at most 0.1, so it only reorders passages whose cosines are close.

[Step 5] Evaluate on the golden set (36 answerable questions)
------------------------------------------------------------------------
  method                 recall@1  recall@3  MRR@20
  ---------------------  --------  --------  ------
  dense only (stage 1)   56%       83%       0.718
  dense + word overlap   56%       83%       0.718
  dense + cross-encoder  72%       92%       0.820
  ceiling (recall@20)          97%
  ...

[Step 6] Latency per query, per stage
------------------------------------------------------------------------
  stage                          mean ms  median ms  max ms
  -----------------------------  -------  ---------  ------
  stage 1: embed query + search  9.3      9.1        11.0
  stage 2: word overlap          0.4      0.4        0.6
  stage 2: cross-encoder         593.3    524.5      1018.2
  cross-encoder pairs scored   720 (20/query)
  ...

[Step 7] Where the cross-encoder moved the right passage up
------------------------------------------------------------------------
  first right passage  questions
  -------------------  ---------
  moved up             8
  unchanged            23
  moved down           5

  q14 (lookup): I just checked out and picked the wrong size. Can I fix it myself?
    first right passage: rank 19 before -> rank 1 after re-ranking
    top passage before: sizing-guide.html#255  Last updated: August 3, 2026 This guide helps y...
    top passage after:  order-changes-cancellations.md#188  If an order ships to the wrong address because ...

  q01 (lookup): I bought a jacket online and never wore it, tags still on. How long do I have to send it back?
    first right passage: rank 7 before -> rank 1 after re-ranking
    top passage before: care-guide-down-jacket.md#22  Store the jacket uncompressed, on a wide hanger...
    top passage after:  returns-policy.md#228  Unused items in their original condition can be...
```

## Experiment

1. Set `K_CANDIDATES` to 5, 10, and 50. Plot the ceiling, the cross-encoder's recall@1, and its mean latency against K. Where does a larger K stop paying off?
2. Change `OVERLAP_WEIGHT` to 0.5 and 1.0. Does the word-overlap re-ranker start changing the metrics, and in which direction?
3. Make `passage_text()` return only `passage.text`, without the section heading. How much do the cross-encoder's recall@1 and MRR change?
4. Print the five questions where the cross-encoder moved the right passage down. Read the passages it preferred: are they wrong, or do they state the same fact from a document the golden label does not list?
5. Feed the re-ranker the RRF-fused candidates from 05.05 instead of dense only (copy the fusion function into this lesson). Does the higher ceiling turn into higher recall@1?

## Exercises

Open `exercises.py`.

1. **Easy:** `rerank(candidates, scores)`: a stable sort by descending score, with a `ValueError` on mismatched lengths.
2. **Medium:** `rank_of_first_relevant(docs, relevant)`: the 1-based rank of the first relevant document, or `None`.
3. **Hard:** `two_stage(query, retrieve, score, k_retrieve, k_final)`: retrieve, score all candidates in exactly one call (none when there are no candidates), sort, and cut, with argument validation.

```bash
uv run pytest modules/06-rag/04-reranking --target=exercises
```

## Common Pitfalls

- **Re-ranking the whole corpus.** A cross-encoder scores pairs one forward pass at a time; over 332 passages that is about 10 s per query on this CPU, and it grows linearly with the corpus.
- **Expecting re-ranking to fix retrieval misses.** It cannot exceed stage 1's recall@K. Measure the ceiling first.
- **Treating logits as probabilities.** A score of −2.2 can be the second-best passage. Compare orders, or apply a sigmoid and calibrate before using thresholds.
- **Timing the first call.** The first `predict` pays one-time initialisation. Warm up before measuring, as `main()` does.
- **Assuming a web-trained re-ranker suits your domain.** Here it moved the right passage down on 5 of 36 questions. Evaluate on your own golden set.
- **Unstable sorting.** Without a stable sort, ties reorder randomly between runs, and tests become flaky.

## Industry Reality Check

- **Established:** two-stage retrieve-then-rerank with a cross-encoder over 20 to 100 candidates; re-ranking after hybrid fusion; measuring the stage 1 ceiling separately.
- **Emerging:** LLM-based re-rankers, late-interaction retrievers that sit between the two encoders, and re-rankers fine-tuned on a company's own query logs.
- **Likely hype:** "add a re-ranker and RAG quality jumps". Here it raised recall@1 from 56% to 72%, a large gain, while moving 5 questions the wrong way and adding about 590 ms per query on CPU. Whether that trade is worth it depends on your data and latency budget.

## Key Takeaways

- A bi-encoder encodes question and passage separately (fast, precomputable); a cross-encoder reads them together with joint attention (accurate, query-time only).
- Two-stage retrieval uses the bi-encoder to find K candidates and the cross-encoder to order them; stage 2 cost ≈ K × time per pair.
- On 36 questions the cross-encoder raised recall@1 from 56% to 72% and MRR from 0.718 to 0.820, for 593 ms per query versus 9.3 ms for stage 1.
- Re-ranking cannot beat stage 1's ceiling (97% recall@20 here), and it moved the right passage down on 5 questions.
- A no-model word-overlap re-ranker changed nothing measurable; the gain came from the model.

## Go Deeper

- 📄 **Passage Re-ranking with BERT**, Nogueira and Cho, 2019 (Intermediate). The short paper that showed a transformer reading query and passage together re-ranks search results far better than earlier methods. [arxiv.org](https://arxiv.org/abs/1901.04085)
- 🛠 **Sentence Transformers documentation: Cross-Encoders**, UKP Lab / Hugging Face (Beginner). How `CrossEncoder` works, the pretrained MS MARCO re-rankers, and the retrieve-and-rerank pattern. [sbert.net](https://www.sbert.net/)
- 📄 **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks**, Reimers and Gurevych, 2019 (Advanced). Explains the bi-encoder side and why it is fast enough for search, with comparisons against cross-encoders. [arxiv.org](https://arxiv.org/abs/1908.10084)

## Next

[06.05 — Query Rewriting, Multi-Query, and HyDE](../05-query-transformation/README.md)
