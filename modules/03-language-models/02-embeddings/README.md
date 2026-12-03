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

## Where You've Seen This

Semantic search ("find help articles like this question"), duplicate-ticket detection,
recommendation ("customers who read this also read"), clustering feedback into themes, and the
retrieval step of every RAG system (Module 06) all run on embeddings. Embedding models are
small and cheap compared with chat models, so they're often run locally.

## How It Actually Works

### Cosine similarity

cos(θ) = (a · b) / (‖a‖ ‖b‖)

The dot product a · b sums the element-wise products. Dividing by both lengths keeps only the
**angle**: 1 means the same direction, 0 unrelated (perpendicular), −1 opposite. If vectors are
normalized to length 1 first, cosine is just the dot product, so a whole similarity matrix is
one matrix multiply: `vectors @ vectors.T` (01.10).

### Where the vectors come from

A sentence-transformers model is a small Transformer (03.05). It reads the tokens, produces one
vector per token, averages them (mean pooling), and normalizes. It was trained with a
**contrastive** objective: pull pairs of texts that mean the same (question/answer,
paraphrases) together and push unrelated pairs apart. That training, not anything in the
architecture, is why "billed me two times" lands near "charged twice".

`all-MiniLM-L6-v2` has 6 layers, 22 million parameters, and 384 dimensions. It is fast on a
CPU and a common default for English.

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
