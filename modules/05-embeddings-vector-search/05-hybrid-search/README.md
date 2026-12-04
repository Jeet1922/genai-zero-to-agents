# 05.05 — Hybrid Search: BM25, Vectors, and Rank Fusion
> Prerequisites: [05.04](../04-vector-databases/README.md) | Time: 1.5 h | Requires: local
> Library versions: rank-bm25 0.2.2, sentence-transformers 6.3.0, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Explain why keyword search still matters next to embeddings, with examples of queries each one gets wrong.
2. Compute a BM25 score by hand, and explain what k1, b, and idf each do.
3. Combine a keyword ranking and a vector ranking with reciprocal rank fusion (RRF) and with weighted min-max fusion, and explain why raw scores cannot simply be added.
4. Evaluate BM25, dense, and hybrid retrieval with recall@k and MRR, and read the results honestly, including when hybrid loses.

## Connecting to What You Know

You have used both halves of this lesson already. A full-text search index (the kind behind a
search box in a database or a log tool) is an **inverted index**: a map from each word to the
list of documents that contain it. It answers "which passages contain `HP-TENT-2P`?" exactly
and quickly. The embedding search from 05.02 to 05.04 answers a different question: "which
passages mean something like this?". Each one fails where the other is strong. **Hybrid
search** runs both and merges the two ranked lists, the way a federated search merges results
from two backends. The interesting part is the merge, because the two backends score on
completely different scales.

## The Big Idea (Plain English)

Imagine two assistants in a records office. The first is a clerk with a perfect index card
system. Ask for "order HP-207604" or "form SEV2" and the clerk finds every file that contains
those exact characters, instantly. Ask "how much do I need to spend so shipping is free?" and
the clerk looks for files containing "spend", "need", and "pay", and hands you whatever has the
most of those words, even if it is about something else.

The second assistant has read everything and understands topics. Ask about free shipping and
they bring the file that says "orders of $75 or more ship free", although it shares almost no words
with your question. Ask for a specific part code, and they bring files about "similar-sounding"
products, because to them all tent pole codes feel alike.

You ask both, and each hands you a ranked pile. You cannot compare their confidence: the clerk
says "17 matching words", the reader says "73% sure". So you ignore the confidence and look at
positions. A file that sits near the top of *both* piles is very likely right. A file at the top
of one pile and missing from the other is a maybe. That is reciprocal rank fusion.

Where the analogy breaks down: the clerk does not count every word equally. Rare words (a part
code) count for much more than common ones ("the"). And the "reader" does not understand in
any human sense. It compares vectors, so it can be confidently wrong about numbers, negation,
and codes it never saw during training.

## Where You've Seen This

- **E-commerce search.** Shoppers type SKUs, model numbers, and brand names, which need exact matching, and also "warm jacket for skiing", which needs meaning.
- **Support and documentation search.** Error codes (`E-4012`), command names, and ticket numbers sit next to vague questions like "why did my payment fail?".
- **Enterprise RAG systems.** Many production retrieval stacks run a keyword retriever and a vector retriever in parallel, fuse them, and then re-rank the top candidates (06.04).
- **Search engines and databases** that offer "hybrid" or "keyword plus semantic" query modes are implementing some version of this lesson.

## How It Actually Works

### The problem: each retriever has a blind spot

Step 2 and step 4 of the run ask the same question, "Are HP-TENT-2P poles covered by the
warranty?", of a keyword scorer and of the embedding model.

| rank | BM25 (keywords) | dense (embeddings) |
|---|---|---|
| 1 | `spec-sheet-alpine-trekking-poles.html#271` (16.63) | `spec-sheet-ridgeline-2p-tent.html#297` (0.723) |
| 2 | `spec-sheet-ridgeline-2p-tent.html#297` (15.15) | `care-guide-tent.md#54` (0.702) |
| 3 | `warranty-policy.md#323` (12.39) | `warranty-policy.md#330` (0.599) |

BM25's top hit is the trekking poles spec sheet: it matched "poles" and "warranty" strongly but
is about the wrong product. Its rank 3 is the warranty table that lists products by SKU, found
because the exact code `hp-tent-2p` appears in it (that table row holds the answer: tent poles
are covered for 5 years). The dense retriever ranks the tent's own spec
sheet first and finds a warranty passage about a snapped tent pole, by meaning. Neither list is
clearly better. Two other questions from step 8 show each blind spot in its purest form:

- **q07:** "How much do I need to spend so I don't pay for delivery?" Dense puts a right passage at rank 1. BM25 has none in its top 10. The rarest words its top passage shares with the question are "i", "delivery", and "how".
- **q10:** "Another shop sells the same tent for less. Will you match their price?" BM25 ranks the price-adjustment policy first (it shares "match", "less", "same"). Dense puts a right passage at rank 5.

Keyword search wins on exact strings: product codes, SKUs, error codes, names, rare terms.
Embedding search wins on paraphrase: the question and the answer say the same thing in
different words. A system that serves real users gets both kinds of query.

### Intuition, built step by step

**Step 1: the inverted index.** Tokenize every passage, then record, for each token, which
passages contain it and how often. A query only touches the lists of its own tokens, which is
why keyword search is fast at any corpus size.

```mermaid
flowchart LR
    subgraph Passages
        D1["D1: warranty covers tent poles"]
        D2["D2: trekking poles fold small and poles lock fast"]
        D3["D3: return unused items within 60 days"]
    end
    subgraph "Inverted index (term -> postings)"
        W["warranty -> (D1, tf 1)"]
        P["poles -> (D1, tf 1), (D2, tf 2)"]
        R["return -> (D3, tf 1)"]
    end
    D1 --> W
    D1 --> P
    D2 --> P
    D3 --> R
```

*What to notice:* the query "warranty poles" reads two short lists and never looks at D3.

**Step 2: count matches (term frequency).** The simplest score is "how many times do the query
words appear?". The **term frequency** tf(t, d) is the number of times term t occurs in passage d.
Counting alone has two flaws: "the" counts as much as "hp-tent-2p", and a passage that repeats
"poles" ten times scores ten times higher than one that says it once.

**Step 3: weight rare words more (inverse document frequency).** The **document frequency**
df(t) is the number of passages that contain t. A word in nearly every passage tells you nothing.
A word in 3 of 332 passages is a strong signal. The **inverse document frequency** idf(t) is a
weight that is large for small df and small for large df. **TF-IDF** multiplies the two:
tf × idf, typically with idf = ln(N / df), where N is the number of passages.

**Step 4: stop rewarding repetition (saturation).** The second "refund" in a passage is good
evidence. The tenth adds almost nothing. BM25 replaces the raw tf with a curve that flattens out.

**Step 5: discount long passages (length normalization).** A long passage contains more words
of every kind, so it matches more query words by chance. BM25 scales the tf curve by how long
the passage is compared with the average.

BM25 (Best Match 25, from the Okapi research system) is TF-IDF plus steps 4 and 5. It has been
the standard keyword ranking function in search engines for decades.

### Precise definition: BM25

For a query with tokens q₁ … qₙ and one passage d:

score(q, d) = Σᵢ idf(qᵢ) × tf(qᵢ, d) × (k1 + 1) / ( tf(qᵢ, d) + k1 × (1 − b + b × |d| / avgdl) )

Every symbol:

- **Σᵢ**: add one term per query token. A repeated query token counts again (the lesson and rank_bm25 both do this).
- **tf(qᵢ, d)**: how many times token qᵢ occurs in passage d. A count, no unit.
- **|d|**: length of passage d in tokens. **avgdl**: the average passage length in tokens over the corpus. Step 2 of the run reports 57.7.
- **k1**: the saturation parameter. With k1 = 1.5 (the lesson's value), the tf part rises from 1.0 at tf = 1 toward a ceiling of k1 + 1 = 2.5. Larger k1 means repeats keep adding score for longer. k1 = 0 ignores tf entirely (any match counts once).
- **b**: the length normalization strength, between 0 and 1. b = 0 ignores length. b = 1 scales fully by |d| / avgdl. The lesson uses 0.75, the common default.
- **idf(t)**: the rarity weight. The lesson uses idf(t) = ln( (N − df(t) + 0.5) / (df(t) + 0.5) + 1 ), with N passages and df(t) passages containing t. The 0.5 terms smooth small counts. The "+ 1" inside the logarithm keeps idf positive for every term. This form is the one used by Lucene-based search engines.

What the parts do: the middle fraction is the saturated, length-adjusted term frequency. For a
passage of exactly average length, the bracket (1 − b + b × |d| / avgdl) equals 1, and the
fraction is tf × 2.5 / (tf + 1.5):

| tf | 1 | 2 | 3 | 5 | 10 | 100 |
|---|---|---|---|---|---|---|
| tf × 2.5 / (tf + 1.5) | 1.000 | 1.429 | 1.667 | 1.923 | 2.174 | 2.463 |

The first occurrence counts 1.0, the tenth occurrence brings the total only to 2.17, and no
number of repeats passes 2.5. The idf in front then decides how much each word is worth. Scores
are unbounded positive numbers: they depend on query length and corpus statistics, and they mean
nothing outside one query.

The same in NumPy, for one term over all passages (this is the inner loop of `BM25.scores()`):

```python
import numpy as np

tf = np.array([1, 2, 0])  # count of the term in each passage
lengths = np.array([4, 8, 6])  # passage lengths in tokens
k1, b = 1.5, 0.75
idf = np.log((3 - 2 + 0.5) / (2 + 0.5) + 1)  # N = 3 passages, df = 2
norm = k1 * (1 - b + b * lengths / lengths.mean())
contribution = idf * tf * (k1 + 1) / (tf + norm)  # 0 where tf = 0
```

### Worked example by hand: three passages, two query words

The passages from the diagram: D1 "warranty covers tent poles" (4 tokens), D2 "trekking poles
fold small and poles lock fast" (8 tokens), D3 "return unused items within 60 days" (6 tokens).
Query: "warranty poles". N = 3, avgdl = (4 + 8 + 6) / 3 = 6. Use k1 = 1.5 and b = 0.75.

**idf.**

| term | df | (N − df + 0.5) / (df + 0.5) | idf = ln(that + 1) |
|---|---|---|---|
| warranty | 1 (D1) | 2.5 / 1.5 = 1.667 | ln(2.667) = 0.981 |
| poles | 2 (D1, D2) | 1.5 / 2.5 = 0.600 | ln(1.600) = 0.470 |

**Length factor** k1 × (1 − b + b × |d| / avgdl):

- D1: 1.5 × (0.25 + 0.75 × 4/6) = 1.5 × (0.25 + 0.50) = 1.125
- D2: 1.5 × (0.25 + 0.75 × 8/6) = 1.5 × (0.25 + 1.00) = 1.875

**Saturated tf** tf × 2.5 / (tf + length factor), then multiply by idf:

| passage | term | tf | saturated tf | × idf |
|---|---|---|---|---|
| D1 | warranty | 1 | 2.5 / 2.125 = 1.176 | 0.981 × 1.176 = 1.154 |
| D1 | poles | 1 | 2.5 / 2.125 = 1.176 | 0.470 × 1.176 = 0.553 |
| D2 | poles | 2 | 5.0 / 3.875 = 1.290 | 0.470 × 1.290 = 0.607 |

**Totals.** D1 = 1.154 + 0.553 = 1.707. D2 = 0.607. D3 = 0 (no query word). D1 wins because it
contains the rarer word. D2 says "poles" twice, yet its score for "poles" is only 10% higher
than D1's (0.607 against 0.553): saturation limits the repeat, and D2's above-average length
costs it a little. With b = 0, D2's length factor would be 1.5 and its saturated tf
5.0 / 3.5 = 1.429, giving 0.470 × 1.429 = 0.671.

### Why rank_bm25 gives "the" a different idf

Step 3 checks the from-scratch BM25 against the `rank_bm25` library's `BM25Okapi` with the same
k1 and b. They agree on the top passage for 29 of 36 questions, the top-5 lists overlap 85% on
average, and 15 of 36 top-5 lists are identical. The scoring formula is the same. The idf is not:

| term | our idf | rank_bm25 idf |
|---|---|---|
| the | 0.14 | 1.16 |
| return | 2.42 | 2.33 |
| hp-tent-2p | 4.56 | 4.54 |

`BM25Okapi` computes idf as ln( (N − df + 0.5) / (df + 0.5) ), without the "+ 1". That value is
negative for any term in more than half the passages. In the worked example, "poles" (in 2 of 3
passages) would get ln(0.600) = −0.511, so a passage would *lose* score for containing a query
word. The library avoids negative weights with a floor: it replaces every negative idf with
epsilon × the average idf over the vocabulary, where epsilon defaults to 0.25. "the" appears in
290 of 332 passages, so its raw value is ln(42.5 / 290.5) = −1.92, and the floor replaces it
with 1.16. That floor is higher than the lesson's 0.14, so the library weights "the" more than
the lesson does. For rare words the two formulas nearly agree: "+ 1" inside the log matters
little when the ratio is already large, which is why `hp-tent-2p` gets 4.56 against 4.54. The
lesson's variant is smooth and never negative, so it needs no floor.

### Dense and sparse retrieval fail differently

BM25 vectors are **sparse**: conceptually one dimension per vocabulary token (2,637 here), almost
all zero for any one passage. Embedding vectors are **dense**: 384 numbers, all non-zero.

| | sparse (BM25) | dense (embeddings) |
|---|---|---|
| matches | exact tokens | meaning, paraphrase |
| strong on | codes, SKUs, names, numbers, rare terms, new words | synonyms, questions phrased unlike the answer |
| typical failure | vocabulary mismatch ("delivery" vs "shipping"), matching on common words | near-miss codes, negation, numbers, unseen jargon |
| needs | a tokenizer | an embedding model and GPU or CPU time |
| explainable | yes: shared terms and weights | hard: a score from 384 numbers |

The lesson's tokenizer keeps hyphenated codes whole (`HP-TENT-2P` becomes `hp-tent-2p`), which
is what lets BM25 match a SKU exactly. It does not remove **stopwords** (very common words such
as "the", "i", "how"). That choice hurts BM25 on this corpus. Step 8 shows it: for q06 the
rarest terms BM25's top passage shared with the question were `'my'`, `'i'`, `'what'`, so the
match came from pronouns and question words, not from "zipper" or "jacket". It still counted as
a hit, because the evaluation is per document and that passage is from `faq.html`, the source
document. For q19 the rarest shared terms were `'long'`, `'have'`, `'how'`. First-person words
are rare in documentation written in the third person, so they get a high idf, and questions are
full of them. Experiment 1 removes stopwords.

### Fusing two rankings: the scale problem

You have a BM25 score and a cosine similarity per passage. Adding them does not work. Take three
passages:

| passage | BM25 | cosine | raw sum |
|---|---|---|---|
| X | 12.0 | 0.60 | 12.60 |
| Y | 3.0 | 0.72 | 3.72 |
| Z | 0.0 | 0.55 | 0.55 |

BM25 ranges over tens, cosine over a fraction of one unit, so the raw sum is just the BM25 ranking.
The dense retriever's opinion (Y is best) is lost.

**Min-max weighted fusion.** For each query, rescale each retriever's scores to [0, 1] with
(s − min) / (max − min), then blend: fused = α × dense + (1 − α) × keyword, where **α** (alpha) is the
dense retriever's share.

| passage | BM25 scaled | cosine scaled | α = 0.3 | α = 0.5 | α = 0.7 |
|---|---|---|---|---|---|
| X | (12 − 0) / 12 = 1.000 | (0.60 − 0.55) / 0.17 = 0.294 | 0.788 | 0.647 | 0.506 |
| Y | 3 / 12 = 0.250 | 0.17 / 0.17 = 1.000 | 0.475 | 0.625 | 0.775 |
| Z | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

X wins at α = 0.3 and 0.5, Y wins at 0.7. Two weaknesses follow from the table. The winner
depends on α, which you have to tune. And min-max depends on each query's best and worst score,
so one outlier squashes every other score toward 0: if Z had a cosine of 0.10, X's scaled cosine
would jump from 0.294 to 0.806. The "distance" between scores carries different information for
each retriever and each query.

**Reciprocal rank fusion (RRF).** Throw the scores away and use only positions:

RRF(d) = Σ over rankings r of 1 / (k + rankᵣ(d))

- **rankᵣ(d)**: the position of passage d in ranking r, starting at 1. If d is not in ranking r, that ranking adds nothing.
- **k**: a constant that damps the advantage of the very top positions. The original paper (Cormack, Clarke, and Büttcher, 2009) used k = 60, and so does the lesson.
- The lesson fuses the top 50 passages from each retriever (`FUSION_DEPTH = 50`).

With k = 60, rank 1 is worth 1/61 = 0.0164 and rank 10 is worth 1/70 = 0.0143. The gap between
positions is small, so *appearing in both lists* matters more than being first in one. The run
prints the key comparison: rank 1 in one list alone is 1/61 = 0.0164, and rank 3 in both lists is
2/63 = 0.0317.

### Worked example by hand: RRF on two rankings of four passages

BM25 ranks A, B, C, D. Dense ranks C, A, D, B. k = 60.

| passage | BM25 rank | dense rank | 1/(60 + BM25 rank) | 1/(60 + dense rank) | RRF |
|---|---|---|---|---|---|
| A | 1 | 2 | 1/61 = 0.016393 | 1/62 = 0.016129 | 0.032522 |
| C | 3 | 1 | 1/63 = 0.015873 | 1/61 = 0.016393 | 0.032266 |
| B | 2 | 4 | 1/62 = 0.016129 | 1/64 = 0.015625 | 0.031754 |
| D | 4 | 3 | 1/64 = 0.015625 | 1/63 = 0.015873 | 0.031498 |

Fused order: A, C, B, D. A is first because it is near the top of both lists. C beats B because
C's ranks (3 and 1) sum to less than B's (2 and 4). With a small k such as 1, rank 1 is worth 1/2
and rank 2 only 1/3, so single first places dominate: the scores become A 0.833, C 0.750, B 0.533,
D 0.450. Same order here, but much larger gaps.

Now check a real row from step 5. `spec-sheet-ridgeline-2p-tent.html#297` was rank 2 in BM25 and
rank 1 in dense: 1/62 + 1/61 = 0.016129 + 0.016393 = 0.0325, as printed. The trekking poles
passage (BM25 1, dense 4) gets 1/61 + 1/64 = 0.0320. The tent's own spec sheet beats the wrong
product, because both retrievers liked it.

```mermaid
flowchart LR
    Q[query] --> T[tokenize] --> BM["BM25 over inverted index<br/>top 50"]
    Q --> E[embed] --> DV["cosine over passage matrix<br/>top 50"]
    BM --> F["RRF: sum of 1/(60 + rank)"]
    DV --> F
    F --> R["fused ranking"] --> RR["optional re-ranker (06.04)"]
```

*What to notice:* the two retrievers never exchange scores. Only their ranked id lists reach
the fusion step.

### Measuring it: recall@k and MRR

The metrics are the ones from 05.02. A hit is a passage from one of the question's source
documents. **recall@k** is the share of questions with at least one hit in the top k.
**MRR@10** (mean reciprocal rank) averages 1 / (rank of the first hit), counting 0 when there is
no hit in the top 10. Three questions with first hits at ranks 1, 3, and none give
MRR = (1 + 1/3 + 0) / 3 = 0.444. Recall@5 asks "is it in the context we would hand an LLM?", and
MRR asks "how near the top?".

### Reading the real results honestly

Step 6, on the 36 answerable golden questions:

| method | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|
| BM25 | 19% | 53% | 0.348 |
| dense | 53% | 92% | 0.684 |
| hybrid (RRF) | 42% | 94% | 0.610 |

- **Dense beat hybrid on recall@1 and MRR here.** Dense put a right passage first for 19 of 36 questions, RRF for 15. On this corpus BM25 is weak, and RRF gives the weak retriever an equal vote, so it pushes some correct dense rank-1 passages down.
- **RRF had the best recall@5**: 94% against 92%, which is 34 against 33 questions out of 36. One question. Fusion helps most at depth: a passage that one retriever misses can still reach the top 5 through the other.
- **BM25 alone was weak** (53% recall@5), largely because the questions are paraphrases and the tokenizer keeps stopwords.
- **On the exact-term probe set, hybrid won.** Step 7's probe row (5 extra questions that hinge on codes such as `HP-POLE-TIP` and `SEV4`) gives MRR 0.80 for BM25, 0.90 for dense, and 1.00 for RRF. Every probe had a right passage at rank 1 after fusion. Five questions is a small sample, and they are not part of the golden-set numbers.
- **Per type**, dense and RRF tie on recall@5 for the table, multi_doc, and conflict questions, while RRF's MRR is lower on table (0.55 against 0.80) and multi_doc (0.54 against 0.79).

The dense numbers here differ slightly from 05.02's because this lesson embeds the section
heading together with the passage text, while 05.02 embedded the text alone.

**Weighted fusion vs RRF.** Step 9 tries three α values on the same 36 questions:

| fusion | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|
| weighted, α = 0.3 | 31% | 72% | 0.492 |
| weighted, α = 0.5 | 36% | 89% | 0.587 |
| weighted, α = 0.7 | 44% | 92% | 0.648 |
| RRF, k = 60 | 42% | 94% | 0.610 |

α = 0.7 beats RRF on recall@1 and MRR because it leans toward the stronger retriever. But α was
picked by looking at the same 36 questions it is scored on, which is the overfitting trap from
02.06. To tune α honestly, pick it on one set of questions and report it on another. RRF has
nothing to tune, which makes it a safe default when you have no labeled questions yet.

### Why hybrid is common in production despite this result

On this corpus, with these questions, dense retrieval alone ranked best. That is a real finding,
and it is why you measure on your own data instead of copying an architecture. Teams still run
hybrid search for three reasons. First, robustness across query types: real traffic mixes
paraphrases with codes, names, and error strings, and the probe row shows the keyword half
rescuing exact-term queries. Second, it covers vocabulary the embedding model never learned
(new product names, internal jargon). Third, fusion is usually followed by a **re-ranker**
(06.04), a slower model that reads the query and each candidate together and reorders the top
20 to 50. With a re-ranker, recall@k of the candidate list matters most, and that is the metric
where RRF was best.

### Why it is designed this way

- **Why BM25 and not TF-IDF?** TF-IDF rewards repetition linearly and ignores length, so long and repetitive passages win. BM25's saturation and length normalization fix both with two parameters.
- **Why ranks and not scores in RRF?** Scores from different systems have different scales, distributions, and meanings per query. Ranks are always comparable.
- **Why k = 60?** It was chosen empirically in the original paper and works well across many collections. It makes positions near the top count only slightly more than positions further down.
- **Why fuse the top 50 and not everything?** Beyond a few dozen positions, the contributions are tiny and the candidates are rarely relevant. A fixed depth also bounds the work.

### Variants and related ideas

- **BM25F and field weights:** score titles, headings, and body separately with different weights.
- **Learned sparse retrieval** (for example SPLADE): a model assigns weights to vocabulary terms, including terms not in the text, combining exact matching with some learned meaning.
- **Weighted RRF:** multiply each ranking's contribution by a per-retriever weight.
- **Query routing:** detect a code pattern (`HP-...`) and send that query to keyword search only.
- **Built-in hybrid search** in search engines and some vector databases, usually offering RRF or a weighted blend.

### Failure modes and limits

- **Fusing with a weak retriever** lowers top-1 quality, as the run shows. Measure each retriever alone before fusing.
- **Tokenizer mismatch.** If documents and queries are tokenized differently (`HP-TENT-2P` split in one and whole in the other), exact matching silently fails.
- **Stopwords and question words** dominate BM25 when they are rare in the documents.
- **Languages and morphology.** Without stemming, "return", "returns", and "returned" are three different tokens.
- **Tuning on the test set.** Any α or k chosen by looking at the evaluation questions overstates quality.

### Check your understanding

1. In BM25 with k1 = 1.5, b = 0.75, a term appears 3 times in a passage of exactly average length. What is its saturated tf, and what is the most it could ever be?

<details><summary>Answer</summary>

The length factor is 1.5 × (0.25 + 0.75 × 1) = 1.5. Saturated tf = 3 × 2.5 / (3 + 1.5) = 7.5 / 4.5 = 1.667. The ceiling is k1 + 1 = 2.5.

</details>

2. A term appears in 300 of 332 passages. Compute the lesson's idf and the raw `BM25Okapi` value before its floor.

<details><summary>Answer</summary>

Ratio = (332 − 300 + 0.5) / (300 + 0.5) = 32.5 / 300.5 = 0.108. The lesson's idf = ln(1.108) = 0.103. `BM25Okapi` computes ln(0.108) = −2.22, which is negative, so the library replaces it with 0.25 × the average idf.

</details>

3. Passage P is rank 1 in BM25 and absent from the dense top 50. Passage Q is rank 5 in both. Which wins under RRF with k = 60?

<details><summary>Answer</summary>

P = 1/61 = 0.0164. Q = 2/65 = 0.0308. Q wins: agreement between retrievers beats a single first place.

</details>

4. Why can't you add a BM25 score of 14.2 and a cosine of 0.68 directly?

<details><summary>Answer</summary>

They are on different scales. BM25 is unbounded and depends on the query's length and terms, while cosine sits between −1 and 1. The sum would follow BM25 almost entirely. You must either rescale each per query (min-max) or use ranks (RRF).

</details>

5. Dense retrieval beat RRF on MRR in this lesson. Give two reasons a team might still deploy hybrid search.

<details><summary>Answer</summary>

Real queries include exact codes and names, where the keyword half helps (hybrid reached MRR 1.00 on the exact-term probes). And with a re-ranker after fusion, recall@k of the candidate list matters most, where RRF scored best (94% recall@5). Hybrid also covers new vocabulary the embedding model never saw.

</details>

## Code Walkthrough

- **`tokenize()`:** the regex `[a-z0-9]+(?:-[a-z0-9]+)*` on lowercased text keeps hyphenated codes as one token. No stopword removal, no stemming.
- **`index_text()`:** both retrievers see the section heading plus the passage text.
- **`class BM25`:** `__init__` builds the inverted index `postings: term -> [(passage index, count)]` and the passage lengths. `idf()` is the "+ 1" formula. `scores()` loops over query tokens and only touches passages in each token's postings list.
- **Step 3:** `BM25Okapi(docs_tokens, k1=K1, b=B)` from rank_bm25, compared on top-1 and top-5 overlap, plus the idf table.
- **Step 4:** `normalize_rows()` and one matrix product `matrix @ q` give the cosine with every passage.
- **`reciprocal_rank_fusion()`:** 1 / (k + rank) summed per id, sorted by score with ties broken by id.
- **`min_max()` and `weighted_fusion()`:** per-query rescaling and the α blend.
- **`evaluate()` and `first_relevant_rank()`:** recall@1, recall@5, and MRR@10 at the document level. Unanswerable questions are excluded, and the five `EXACT_TERM_PROBES` are reported in their own row only.
- **Step 8:** picks the questions with the largest reciprocal-rank gap in each direction, and prints the rarest shared terms of BM25's top passage.

## Run It

```bash
uv run python modules/05-embeddings-vector-search/05-hybrid-search/main.py
```

Output (captured in CI; trimmed):

```text
[Step 1] Load and tokenize the passages
------------------------------------------------------------------------
  passages                     332
  vocabulary                   2,637 distinct tokens
  tokenize(sample query)       ['are', 'hp-tent-2p', 'poles', 'covered', 'by', 'the', 'warranty']

[Step 2] BM25 from scratch (k1=1.5, b=0.75)
------------------------------------------------------------------------
  average passage length       57.7 tokens
  term        passages containing it  idf
  ----------  ----------------------  ----
  the         290                     0.14
  warranty    38                      2.16
  poles       19                      2.84
  hp-tent-2p  3                       4.56

  "Are HP-TENT-2P poles covered by the warranty?"
  rank  passage id                                 BM25   text
  ----  -----------------------------------------  -----  --------------------------------------------
  1     spec-sheet-alpine-trekking-poles.html#271  16.63  The Alpine Trekking Poles have a list pri...
  2     spec-sheet-ridgeline-2p-tent.html#297      15.15  The Ridgeline 2P Tent has a list price of...
  3     warranty-policy.md#323                     12.39  | Product | SKU | Coverage period | Notes...

[Step 3] Check against the rank_bm25 library
------------------------------------------------------------------------
  questions compared           36
  same top-1 passage           29/36
  average top-5 overlap        85%
  identical top-5 sets         15/36
  term        our idf  rank_bm25 idf
  ----------  -------  -------------
  the         0.14     1.16
  return      2.42     2.33
  hp-tent-2p  4.56     4.54

[Step 4] Dense retrieval: one matrix multiply
------------------------------------------------------------------------
  embedder                     sentence-transformers/all-MiniLM-L6-v2
  matrix shape                 (332, 384)
  rank  passage id                             cosine  text
  ----  -------------------------------------  ------  --------------------------------------------
  1     spec-sheet-ridgeline-2p-tent.html#297  0.723   The Ridgeline 2P Tent has a list price of...
  2     care-guide-tent.md#54                  0.702   Send the tent to the Repair Center for fl...
  3     warranty-policy.md#330                 0.599   - **Tent pole snapped while pitching in c...

[Step 5] Reciprocal rank fusion by hand (k=60, top 50 from each)
------------------------------------------------------------------------
  passage id                                 BM25 rank  dense rank  RRF score
  -----------------------------------------  ---------  ----------  ---------
  spec-sheet-ridgeline-2p-tent.html#297      2          1           0.0325
  spec-sheet-alpine-trekking-poles.html#271  1          4           0.0320
  care-guide-tent.md#54                      7          2           0.0311
  warranty-policy.md#323                     3          8           0.0306
  warranty-policy.md#330                     13         3           0.0296
  Rank 1 in one list alone = 1/61 = 0.0164;
  rank 3 in both lists     = 2/63 = 0.0317: agreement wins.

[Step 6] Evaluate on the golden set (36 answerable questions)
------------------------------------------------------------------------
  method        recall@1  recall@5  MRR@10
  ------------  --------  --------  ------
  BM25          19%       53%       0.348
  dense         53%       92%       0.684
  hybrid (RRF)  42%       94%       0.610

[Step 7] Per question type (recall@5 / MRR)
------------------------------------------------------------------------
  type                n   BM25         dense        hybrid (RRF)
  ------------------  --  -----------  -----------  ------------
  lookup              22  50% / 0.30   91% / 0.58   95% / 0.59
  table               5   40% / 0.35   80% / 0.80   80% / 0.55
  multi_doc           6   67% / 0.34   100% / 0.79  100% / 0.54
  conflict            3   67% / 0.67   100% / 1.00  100% / 1.00
  exact_term (probe)  5   100% / 0.80  100% / 0.90  100% / 1.00
  (The probe row is not part of the golden-set numbers above.)

[Step 8] Where each retriever wins (chosen by comparing reciprocal ranks)
------------------------------------------------------------------------

  BM25 wins:
    q10 (lookup): Another shop sells the same tent for less. Will you match their price?
      first right passage: BM25 rank 1, dense rank 5
      BM25 top passage price-adjustment-policy.md#195 shares its rarest terms: ['match', 'less', 'same']
    q06 (lookup): I snagged the zipper pull on my jacket on a branch. What does it cost to fix?
      first right passage: BM25 rank 1, dense rank 3
      BM25 top passage faq.html#82 shares its rarest terms: ['my', 'i', 'what']

  dense wins:
    q07 (lookup): How much do I need to spend so I don't pay for delivery?
      first right passage: BM25 rank >10, dense rank 1
      BM25 top passage faq.html#70 shares its rarest terms: ['i', 'delivery', 'how']
    q19 (lookup): We just closed a SEV2 outage. How long do we have to write up the review?
      first right passage: BM25 rank >10, dense rank 1
      BM25 top passage privacy-policy.md#202 shares its rarest terms: ['long', 'have', 'how']
  ...

[Step 9] Weighted score fusion vs. RRF
------------------------------------------------------------------------
  fusion                             recall@1  recall@5  MRR@10
  ---------------------------------  --------  --------  ------
  weighted, alpha=0.3 (dense share)  31%       72%       0.492
  weighted, alpha=0.5 (dense share)  36%       89%       0.587
  weighted, alpha=0.7 (dense share)  44%       92%       0.648
  RRF, k=60 (no weight to tune)      42%       94%       0.610
  Weighted fusion can beat RRF once alpha is tuned on YOUR data; RRF is the safe default.
```

## Experiment

1. Remove stopwords in `tokenize()` (a small set such as `{"i", "my", "the", "a", "to", "how", "what", "do", "we", "have"}`) and rerun. How do BM25's and RRF's recall@5 and MRR change? Do q06 and q19 move?
2. Change `K1` to 0.5 and to 3.0, and `B` to 0.0 and 1.0. Which setting changes BM25's MRR most on this corpus?
3. Set `RRF_K` to 1 and to 600. How do recall@1 and MRR of the hybrid row move, and why?
4. Split the 36 golden questions into two halves. Pick the best α on the first half, then report it on the second. Does it still beat RRF?
5. Add your own exact-term probe to `EXACT_TERM_PROBES` with a code from `data/company-docs` and see which retriever finds it.

## Exercises

Open `exercises.py`.

1. **Easy:** `tokenize(text)`: lowercase alphanumeric tokens with hyphenated codes kept whole.
2. **Medium:** `bm25_scores(query_tokens, docs_tokens, k1, b)` from scratch, with the "+ 1" idf.
3. **Hard:** `reciprocal_rank_fusion(rankings, k, top_n)` with ties broken by id and only the first occurrence of a duplicate id counted per list.

```bash
uv run pytest modules/05-embeddings-vector-search/05-hybrid-search --target=exercises
```

## Common Pitfalls

- **Adding raw scores from different retrievers.** The retriever with the larger scale silently decides everything. Use RRF or rescale first.
- **Assuming hybrid always wins.** On this corpus, dense alone had the best MRR. Measure each retriever alone and fused on your own questions.
- **Tokenizing codes apart.** A default tokenizer may split `HP-TENT-2P` into `hp`, `tent`, `2p`, which appear everywhere. Check how your tokenizer treats your identifiers.
- **Ignoring stopwords.** Question words and pronouns can dominate BM25 when your documents rarely use them.
- **Tuning α on the evaluation set.** Report on questions you did not tune on.
- **Comparing BM25 implementations by score.** Libraries differ in idf formulas, floors, and tokenization. Compare rankings, not numbers.

## Industry Reality Check

- **Established:** BM25 as the baseline keyword ranker; running keyword and vector retrieval side by side; RRF as the default fusion when no tuning data exists; a re-ranker on the fused candidates.
- **Emerging:** learned sparse retrievers, built-in hybrid query modes in vector databases and search engines, and per-query routing between retrievers.
- **Likely hype:** "hybrid search always improves RAG". It improves robustness across query types, but on paraphrase-heavy questions with a weak keyword side it can lower top-1 quality, as this lesson measured.

## Key Takeaways

- Keyword search matches exact strings (codes, names, rare terms), and embeddings match meaning. Each fails where the other succeeds.
- BM25 is TF-IDF with saturating term frequency (k1), length normalization (b), and a smoothed idf.
- Scores from different retrievers are not comparable. RRF fuses by rank: score = Σ 1 / (60 + rank).
- On this corpus dense retrieval had the best MRR (0.684), RRF the best recall@5 (94%), and hybrid won the exact-term probes (MRR 1.00).
- Tune fusion on held-out questions; use RRF when you have none.

## Go Deeper

- 📄 **Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods**, Cormack, Clarke, and Büttcher, 2009 (Intermediate). The short original RRF paper, with the k = 60 choice and its evaluation. [plg.uwaterloo.ca](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- 📄 **Okapi BM25**, Wikipedia (Beginner). The formula, the idf variants, and BM25F in one page, useful for comparing implementations. [en.wikipedia.org](https://en.wikipedia.org/wiki/Okapi_BM25)
- 🛠 **rank_bm25**, Dorian Brown (Beginner). The library used in step 3; its source shows the idf floor and the other BM25 variants it offers. [github.com](https://github.com/dorianbrown/rank_bm25)

## Next

[06.01 — RAG from Scratch](../../06-rag/01-rag-from-scratch/README.md)
