# 03.02 — Embeddings and Cosine Similarity
> Prerequisites: [03.01](../01-tokenization/README.md) | Time: 1 h | Requires: local (one 90 MB model download)
> Library versions: sentence-transformers 6.3.0, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Explain an embedding as a vector whose direction encodes meaning.
2. Compute cosine similarity from scratch, and explain why normalized dot products are used.
3. Embed text with a local sentence-transformers model.
4. Build a nearest-centroid classifier on embeddings and measure it against word counting.

## Connecting to What You Know

An embedding model is a hash function that preserves *similarity* instead of destroying it:
similar inputs map to nearby points in a high-dimensional space (here 384 numbers). Comparing
two texts becomes comparing two vectors, the same operation as a geometric distance query. That
turns "find documents about this" into a nearest-neighbor search, which Module 05 indexes the
way a database indexes columns.

## The Big Idea (Plain English)

Picture a huge map where every sentence has an address. Sentences about late deliveries live in
one neighborhood, billing complaints in another, and "you billed me two times" lives next door
to "I was charged twice" even though they share no words. An embedding model is the mapmaker,
and cosine similarity measures how close two addresses are.

The mapmaker was not given a list of neighborhoods. It learned where to put things by studying
millions of examples of sentences that mean the same thing ("how do I reset my password?" and
the help article that answers it), and moving each such pair closer together on the map while
moving unrelated sentences apart. After enough of that, any new sentence can be placed on the
map, and its neighbors are the sentences that mean something similar.

To compare two addresses, stand at the center of the map and point at each one. If both arrows
point the same way, the sentences are about the same thing, no matter how far out each one
sits. That angle between arrows is what **cosine similarity** measures. Finding "tickets like
this one" becomes "find the arrows that point closest to this one".

Where the analogy breaks down: a paper map has two directions, north and east. An embedding
map has hundreds (384 here), and none of them has a name like "billing" or "shipping". The
mapmaker also only knows the kinds of sentences it studied, and it places sentences by topic
more than by logic, so "refund approved" and "refund not approved" end up as close neighbors.

## Where You've Seen This

Semantic search ("find help articles like this question"), duplicate-ticket detection,
recommendation ("customers who read this also read"), clustering feedback into themes, and the
retrieval step of every RAG system (Module 06) all run on embeddings. Embedding models are
small and cheap compared with chat models, so they're often run locally.

## How It Actually Works

### The problem: matching words is not matching meaning

In 02.01 you classified support tickets by the words they contain. On twelve messages phrased
in new ways, hand-written rules got 25% right and a word-counting model 50%. The failure is
easy to see in one pair. "You billed me two times for one jacket" and "I was charged twice for
order HP-207604" describe the same problem, yet the only word they share is "for". Any method
that compares word lists, including a SQL `LIKE` query or a keyword search index, scores them
as unrelated. Meanwhile "Two jackets arrived instead of one" shares "two", "one", and "jacket"
with the first message and is about shipping, not billing.

We need a representation of text where *similar meaning* gives *similar numbers*, and a way to
measure "similar" between those numbers. An **embedding** is that representation: a fixed-length
list of numbers (a vector) produced by a model, arranged so that texts with related meanings
get vectors that point in similar directions.

### Intuition, built step by step

**Step 1: a vector is a point, or an arrow from the origin.** A list of 3 numbers such as
`[0.9, 0.1, 0.2]` can be drawn as a point in 3-d space, or as an arrow from `[0, 0, 0]` to that
point. A **vector space** is the set of all such lists of a given length d, together with two
operations: adding vectors element by element, and multiplying a vector by a single number
(scaling). Nothing else is assumed.

**Step 2: give the axes a meaning, by hand.** Step 1 of `main.py` invents three axes:
"about money", "about delivery", and "about damage". Then `refund = [0.9, 0.1, 0.2]` says
"mostly money, a little damage", and `tracking = [0.1, 0.95, 0.1]` says "almost all
delivery". Words about the same topic point the same way.

**Step 3: measure direction, not position.** The arrow for "refund" and the arrow for
"invoice" point almost the same way. A longer arrow in the same direction (say, a long ticket
that mentions money many times) should still count as "about money". So we compare the
**angle** between arrows and ignore their lengths.

**Step 4: let a model choose the axes.** Nobody can hand-label 384 axes for every sentence.
An embedding model learns its own axes from data, which is where the rest of this section goes.

### Precise definition

For two vectors a and b, each of length d (d numbers):

- **Dot product:** a · b = a₁b₁ + a₂b₂ + … + a_d b_d. Multiply matching positions and add. The result is one number. It is large and positive when both vectors are large in the same positions.
- **Length** (also called the **norm**): ‖a‖ = √(a · a) = √(a₁² + a₂² + … + a_d²). This is the ordinary straight-line length of the arrow (Pythagoras in d dimensions).
- **Cosine similarity:** cos(θ) = (a · b) / (‖a‖ ‖b‖), where θ (theta) is the angle between the two arrows. Dividing by both lengths removes the effect of length and keeps only direction.

Cosine similarity ranges from −1 to 1: 1 means the same direction, 0 means perpendicular (no
shared direction), −1 means opposite. It has no unit.

To **normalize** a vector is to divide it by its own length: â = a / ‖a‖. The result has length
1 (a **unit vector**) and the same direction. For unit vectors, cos(θ) = â · b̂, because both
lengths are 1. That turns a batch of comparisons into one matrix multiplication. If `A` has
shape (n, d), one normalized vector per row, and `B` has shape (m, d), then `A @ B.T` has shape
(n, m) and entry (i, j) is the cosine similarity of row i of A with row j of B. Step 3 computes
`vectors @ vectors.T`, a (4, 4) table, and step 4 computes `queries @ cents.T`, a (12, 6)
table.

For unit vectors, straight-line distance and cosine give the same ranking:
‖â − b̂‖² = 2 − 2 cos(θ). The closest vector by distance is the most similar by cosine. Vector
databases (Module 05) rely on this.

### Worked example by hand: three toy vectors

Use the hand-made vectors from step 1 of `main.py`, with axes [money, delivery, damage]:

| word | money | delivery | damage |
|---|---|---|---|
| refund | 0.9 | 0.1 | 0.2 |
| invoice | 0.95 | 0.05 | 0.0 |
| tracking | 0.1 | 0.95 | 0.1 |

**Dot products.**

- refund · invoice = 0.9 × 0.95 + 0.1 × 0.05 + 0.2 × 0.0 = 0.855 + 0.005 + 0 = 0.860
- refund · tracking = 0.9 × 0.1 + 0.1 × 0.95 + 0.2 × 0.1 = 0.090 + 0.095 + 0.020 = 0.205

**Lengths.**

- ‖refund‖ = √(0.81 + 0.01 + 0.04) = √0.86 = 0.9274
- ‖invoice‖ = √(0.9025 + 0.0025 + 0) = √0.905 = 0.9513
- ‖tracking‖ = √(0.01 + 0.9025 + 0.01) = √0.9225 = 0.9605

**Cosines.**

- refund / invoice = 0.860 / (0.9274 × 0.9513) = 0.860 / 0.8822 = 0.975
- refund / tracking = 0.205 / (0.9274 × 0.9605) = 0.205 / 0.8908 = 0.230

"refund" and "invoice" point almost the same way (0.975). "refund" and "tracking" share
little (0.230). With the fourth toy vector, torn = [0.2, 0.1, 0.95], tracking / torn works out
to 0.21 / (0.9605 × 0.9760) = 0.224.

**Why normalize: a length trap.** Make a vector three times as long as tracking:
[0.3, 2.85, 0.3]. Its dot product with refund triples to 0.615, three times the 0.205 we had,
and now beats many genuinely related pairs in a plain dot-product ranking. Its cosine with
refund is still 0.230, because the direction did not change. Normalizing first, or using
cosine, stops long vectors from winning just by being long. `common.llm`'s embedder passes
`normalize_embeddings=True` so every vector has length 1 before you see it.

### Where the vectors come from

#### Words that keep the same company

The oldest widely used idea is that words used in similar contexts have similar meanings.
Imagine counting, across a large support inbox, which words appear within a few positions of
"refund" and of "reimbursement". Both lists would be full of "card", "order", "days", and
"processed". "tent" would sit near "pole", "rain", and "seam". **word2vec** (2013) turns this
into training: give each word a vector, and adjust the vectors so that a word's vector has a
high dot product with the vectors of words that appear near it and a low one with random words.
Two words that keep the same company receive the same pushes, so their vectors end up close.
Nobody tells the model that "refund" and "reimbursement" are synonyms; it follows from the
shared neighbors. The neural bigram model in 03.03 learns vectors the same way, as a side
effect of predicting the next word.

#### From words to sentences: mean pooling

A sentence encoder such as `all-MiniLM-L6-v2` is a small Transformer (03.05). It tokenizes the
text (03.01), and its layers produce one vector per token, where each token's vector has
already absorbed information from the others (03.04). To get one vector per text, it applies
**mean pooling**: average the token vectors position by position, then normalize.

With three tokens and 3-d vectors:

| token | dim 1 | dim 2 | dim 3 |
|---|---|---|---|
| token 1 | 0.2 | 0.6 | 0.0 |
| token 2 | 0.4 | 0.0 | 0.6 |
| token 3 | 0.9 | 0.3 | 0.3 |
| mean | (0.2 + 0.4 + 0.9) / 3 = 0.5 | (0.6 + 0.0 + 0.3) / 3 = 0.3 | (0.0 + 0.6 + 0.3) / 3 = 0.3 |

The mean [0.5, 0.3, 0.3] has length √(0.25 + 0.09 + 0.09) = √0.43 = 0.6557. Normalized, the
sentence vector is [0.762, 0.457, 0.457]. Every text, from three tokens to three hundred, comes
out as a vector of the same size (384 numbers for this model).

```mermaid
flowchart LR
    T["text"] --> TK["tokenizer (03.01)"]
    TK --> TR["Transformer layers<br/>one vector per token"]
    TR --> MP["mean pooling<br/>average over tokens"]
    MP --> N["normalize to length 1"]
    N --> E["embedding: 384 numbers"]
```

*What to notice:* the output size never depends on the input length, so any two texts can be
compared with one dot product.

#### Contrastive training: pull pairs together, push others apart

Mean pooling produces a vector, but untrained layers produce useless ones. Sentence encoders
are trained with a **contrastive** objective on pairs of texts known to match: a question and
its answer, two paraphrases, a title and its article. Each training example has an **anchor**
(one text), a **positive** (its matching text), and one or more **negatives** (texts that do
not match, often just the other examples in the same batch).

For one anchor, compute the cosine with the positive (s_pos) and with a negative (s_neg).
Multiply both by a **scale** (a typical value is 20; it makes small differences in cosine
count). Apply softmax (02.04) to get the model's probability that the positive is the match,
and use **loss** = −log(p_pos), the negative log of that probability. In the two-candidate
case, p_pos = 1 / (1 + e^(20 × (s_neg − s_pos))).

| | s_pos ("charged twice" vs "billed me two times") | s_neg ("charged twice" vs "my tent leaked") | p_pos | loss |
|---|---|---|---|---|
| before training | 0.3 | 0.5 | 1 / (1 + e⁴) = 0.018 | 4.018 |
| after training | 0.8 | 0.1 | 1 / (1 + e⁻¹⁴) = 0.9999992 | 0.0000008 |

Before training, the negative is closer than the positive, so the model puts only 1.8%
probability on the right match and the loss is large. Gradient descent (02.02) changes the
encoder's weights in whatever direction lowers the loss, and the only ways to lower it are to
raise s_pos and to lower s_neg. Repeat that over millions of pairs, and texts that mean the
same thing end up pointing the same way. That training, not anything in the architecture, is
why "billed me two times" lands near "charged twice".

```mermaid
sequenceDiagram
    participant D as Training pair
    participant E as Encoder
    participant L as Loss
    D->>E: anchor, positive, negatives
    E->>L: three normalized vectors
    L->>L: cosines, scale, softmax, -log(p_pos)
    L->>E: gradient: raise s_pos, lower s_neg
```

*What to notice:* the model is never told what any dimension means. It only learns which texts
should be close to which.

`all-MiniLM-L6-v2` has 6 layers, 22 million parameters, and 384 dimensions. It is fast on a
CPU and a common default for English.

### What the dimensions mean, and what they don't

The toy vectors had named axes. Real embedding axes have none. Here is why: rotate every
vector in the space by the same amount. All the angles between vectors stay the same, so every
cosine, and therefore the training loss, is unchanged. The training has no reason to prefer an
axis that lines up with "billing" over any rotated version, so meaning is spread across many
dimensions at once. What carries meaning is the *relative* position of vectors: which ones are
near which. Individual numbers in an embedding are not features you can read or filter on.

### Results on new phrasing

```mermaid
flowchart LR
    T[500 labeled tickets] --> E1[embed each]
    E1 --> C["average per category<br/>= 6 centroids"]
    Q[new message] --> E2[embed]
    E2 --> S["cosine with each centroid"]
    C --> S
    S --> P[closest category]
```

*What to notice:* no training loop at all. The "model" is six average vectors.

| Approach (same 12 new-phrasing messages) | Accuracy |
|---|---|
| Hand-written rules (02.01) | 25% |
| Word-count Naive Bayes (02.01) | 50% |
| Embedding nearest centroid (this lesson) | 92% (11/12) |

The one miss, "Can I swap these boots for a larger pair?", went to *sizing* instead of
*returns*. Arguably it's both. Embeddings capture topic similarity, and the label you want
depends on business rules.

### Similarities are relative

In step 3, "billed me two times" scores 0.37 against "charged twice" but 0.62 against "two
jackets arrived instead of one", which shares words ("two", "one", "jacket") and a sentence
shape. Raw scores depend on the model and aren't calibrated: 0.37 isn't "37% similar". Compare
scores against each other (ranking, nearest centroid) rather than against fixed thresholds,
unless you've tuned a threshold on labeled data.

### Why it is designed this way

- **Why not count words (bag of words, TF-IDF)?** Word-count vectors have one dimension per vocabulary word and are mostly zeros. Two texts with no shared words get cosine 0 however close their meaning. That is the 50% result from 02.01. Word counts are still useful for exact terms such as product codes, which is why later modules combine both (hybrid search).
- **Why a fixed-size dense vector?** Short, fixed-length vectors of real numbers (a **dense** vector, with no structural zeros) can be stored in a column, compared with one dot product, and indexed for fast nearest-neighbor search, the way a B-tree index makes range lookups fast.
- **Why cosine instead of plain distance?** On unit vectors they give the same ranking. Normalizing once at write time makes every later comparison a single dot product, which hardware does fastest.
- **Why a small dedicated model instead of a chat LLM?** A 22-million-parameter encoder runs comfortably on a CPU. Chat models typically have a hundred times more parameters or more, and they are trained to generate text, not to place it on a map.

### Variants and related ideas

- **Bigger and multilingual encoders** (768 to several thousand dimensions) usually rank better and cost more storage and time (Experiment 2).
- **Instruction or prefix models** expect text such as `query: ...` and `passage: ...` so that a short question and a long document land near each other. Use the prefixes the model card specifies.
- **Matryoshka embeddings** are trained so that the first 64 or 128 numbers already work as a smaller embedding.
- **Cross-encoders** read the query and the document together and output one relevance score. They are more accurate and much slower, so they re-rank a short list from an embedding search (re-ranking, later in the course).
- **Sparse learned embeddings** keep one dimension per vocabulary word but learn the weights, mixing keyword matching with learned meaning.

### Failure modes and limits

- **Logic, negation, and numbers.** Contrastive training rewards shared topic. "Refund approved" and "refund not approved", or "$19" and "$1,900", stay close. Do not use raw similarity to decide facts.
- **Domain shift.** A model trained on web text may not know that "HP-207604" is an order ID or that two internal product names are the same thing. Measure on your own labeled pairs before trusting it.
- **Length limits.** The encoder reads at most a few hundred tokens and silently drops the rest. Long documents must be split into chunks first (Module 06).
- **Crowded scores.** Many models give most pairs cosines in a narrow band (the six pairs in step 3 all fall between 0.10 and 0.62). Only the ranking within one model carries information.
- **Mixed models.** Vectors from two models, or two versions of one model, live in unrelated spaces. Re-embed everything when you change models.

### Check your understanding

1. Compute the cosine similarity of [1, 0] and [1, 1] by hand.

<details><summary>Answer</summary>

Dot product = 1 × 1 + 0 × 1 = 1. Lengths: ‖[1, 0]‖ = 1 and ‖[1, 1]‖ = √2 = 1.414. Cosine = 1 / (1 × 1.414) = 0.707, which is the cosine of a 45° angle.

</details>

2. Your vectors are normalized. A colleague computes `vectors @ vectors.T` and gets 1.00 on the diagonal. Why, and what would they get without normalization?

<details><summary>Answer</summary>

Each diagonal entry is a vector's dot product with itself, which is its length squared. For unit vectors that is 1. Without normalization the diagonal would hold each vector's squared length, and the off-diagonal entries would be dot products, not cosines, so longer vectors would look more similar to everything.

</details>

3. In contrastive training, what two things can the encoder change to lower the loss −log(p_pos)?

<details><summary>Answer</summary>

It can raise the similarity between the anchor and its positive, and lower the similarity between the anchor and the negatives. p_pos depends only on the gap s_pos − s_neg, so the loss falls as that gap grows.

</details>

4. Someone proposes filtering tickets by "dimension 17 > 0.3, because dimension 17 is the billing dimension". What is wrong with that?

<details><summary>Answer</summary>

Embedding dimensions have no assigned meaning. Rotating the whole space leaves every cosine and the training loss unchanged, so nothing makes one axis line up with "billing". Meaning is in which vectors are near which. Compare against billing examples or a billing centroid instead.

</details>

## Code Walkthrough

- `cosine()` is the formula in pure Python, used on three hand-made 3-d vectors whose axes we chose ("money", "delivery", "damage"). Real embedding axes have no human-readable meaning.
- `get_embedder("sentence-transformers")` returns `common.llm.SentenceTransformerEmbedder`, which calls `encode(..., normalize_embeddings=True)`.
- `centroids()` averages each category's vectors and re-normalizes.
- `queries @ cents.T` gives a (12, 6) similarity matrix, and `argmax(axis=1)` picks the nearest centroid for each message.
- `main(embedder=...)` accepts any `EmbeddingProvider`. The offline test passes `FakeEmbedder`, which runs instantly without a model.

## Run It

```bash
uv run python modules/03-language-models/02-embeddings/main.py
```

Output (captured in CI; trimmed):

```text
[Step 3] Similar meaning, different words
------------------------------------------------------------------------
  phrase                                   #0    #1    #2    #3
  ---------------------------------------  ----  ----  ----  ----
  #0 You billed me two times for one jack  1.00  0.37  0.62  0.22
  #1 I was charged twice for order HP-207  0.37  1.00  0.26  0.10
  #2 Two jackets arrived instead of one    0.62  0.26  1.00  0.28
  #3 My tent leaked in the rain            0.22  0.10  0.28  1.00

[Step 4] Classify new phrasings by the nearest category centroid
------------------------------------------------------------------------
  message                                       truth           nearest centroid
  --------------------------------------------  --------------  ----------------
  The box never showed up and it has been two   shipping        shipping
  You billed me two times for one jacket        billing         billing
  Why is there an extra $40 on my statement?    billing         billing
  The stove valve is spewing gas                product_defect  product_defect
  Can I swap these boots for a larger pair?     returns         sizing (x)
  Please erase everything you store about me    account         account
  ...
  accuracy on new phrasing     11/12 = 92%
  02.01 word counting, same set 6/12 = 50%
```

## Experiment

1. Replace the centroid classifier with k-nearest-neighbors over all 500 ticket vectors (your exercise 3 solution). Does k=1, 5, or 25 do best?
2. Set `GENAI_EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2` (768 dimensions, slower). Does accuracy change on the 12 messages?
3. Embed "I love this tent" and "I hate this tent". How similar are they? What does that mean for sentiment tasks?
4. Time `embedder.embed` for 500 tickets in one call and in 500 calls of one ticket each.

## Exercises

Open `exercises.py`.

1. **Easy:** `cosine(a, b)` in pure Python, safe for zero vectors.
2. **Medium:** `similarity_matrix(a, b)` with no loops.
3. **Hard:** `knn_classify(train, labels, queries, k)` with similarity-weighted tie-breaking.

```bash
uv run pytest modules/03-language-models/02-embeddings --target=exercises
```

## Common Pitfalls

- **Comparing vectors from different models.** Each model has its own space; mixing them gives meaningless scores.
- **Forgetting to normalize.** A plain dot product rewards long vectors. Normalize, or use cosine.
- **Absolute thresholds.** "Similar if > 0.8" doesn't transfer across models or domains. Tune on labeled pairs.
- **Expecting embeddings to capture negation or numbers.** "Refund approved" and "refund not approved" are close neighbors.
- **Embedding one text at a time.** Batch your calls; it's much faster.
- **Embedding queries and documents differently by accident.** If documents were embedded as `subject. body` (as step 4 does), embed new messages with the same model, prefixes, and preprocessing. A mismatch shows up as accuracy that drops for no visible reason.
- **Reading meaning into single numbers.** An embedding's individual values are not features. Only comparisons between vectors mean anything.

## Industry Reality Check

- **Established:** embeddings for semantic search, deduplication, clustering, and RAG retrieval. Small local models are often good enough.
- **Emerging:** larger multilingual and instruction-tuned embedding models, and "Matryoshka" embeddings that can be truncated to fewer dimensions to save storage.
- **Likely hype:** "embeddings understand your documents." They capture topical similarity well and logic poorly (negation, quantities, who did what). Retrieval quality must be measured (06.07).

## Key Takeaways

- An embedding maps text to a vector, so similar meanings point in similar directions.
- Cosine similarity compares angles. With normalized vectors it's a dot product, and a batch is a matrix multiply.
- Contrastive training is why paraphrases with no words in common land close together.
- Nearest centroid on embeddings scored 92% on new phrasings, against 50% for word counting.
- Scores are relative and model-specific: rank, don't threshold blindly.

## Go Deeper

- 📄 **The Illustrated Word2vec**, Jay Alammar (Beginner). How word vectors are learned, with clear pictures. [jalammar.github.io](https://jalammar.github.io/illustrated-word2vec/)
- 📄 **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks**, Reimers and Gurevych, 2019 (Advanced). The paper behind sentence-transformers. [arxiv.org](https://arxiv.org/abs/1908.10084)
- 🛠 **Sentence Transformers documentation**, SBERT.net (Intermediate). Models, semantic search, and training your own. [sbert.net](https://www.sbert.net/)

## Next

[03.03 — From N-grams to Neural Language Models](../03-ngrams-to-neural-lm/README.md)
