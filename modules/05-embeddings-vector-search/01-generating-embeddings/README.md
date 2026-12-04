# 05.01 — Generating Embeddings
> Prerequisites: [04.07](../../04-llm-apis/07-context-windows/README.md), [03.02](../../03-language-models/02-embeddings/README.md) | Time: 1 h | Requires: local
> Library versions: sentence-transformers 6.3.0, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Embed a whole document corpus into an (n, d) float32 matrix and explain every stage between raw text and a unit-length vector.
2. Calculate the memory a set of vectors needs (n × d × bytes per number) and say what float16, int8, and binary storage trade away.
3. Build an embedding cache whose key changes whenever the model or the text changes.
4. Detect silent truncation at the model's maximum sequence length, and explain why it makes long documents unsearchable past the cut.
5. Choose an embedding model on dimension, maximum length, language, domain, and cost, and apply the query and passage prefixes a model requires.

## Connecting to What You Know

In 03.02 you embedded a dozen messages and compared them. This lesson treats embedding as a
production data pipeline step, the same way you would treat building a search index or a
materialized view. The embedding step is an expensive, deterministic transform: same model plus
same text gives the same vector. You batch it like a bulk insert, you cache its output like any
other derived data, you size its storage like a table, and you invalidate it when its inputs
change, exactly like a build cache keyed on source hashes. In 04.07 you learned that a chat
model has a context window and that text beyond it must be cut or managed. Embedding models have
the same limit, only smaller and silent.

## The Big Idea (Plain English)

Think of a library that wants a "this book is about…" card for every book, so that a visitor's
question can be matched against the cards instead of the books. A professional summarizer
writes the cards. Hiring the summarizer is costly, so the library hands over books in boxes
rather than one at a time (batching). Every card has the same size, so the library can work out
how many filing cabinets it needs before it starts (memory). Cards are filed with a note saying
who wrote them and which edition of the book they describe, so nobody pays for a card twice
(caching), and when the library switches to a different summarizer, every card is rewritten,
because two summarizers describe books in different words (never mix models).

The summarizer has one quirk. They read only the first few pages of each book, then write the
card. They do not tell anyone they stopped. A book whose key chapter starts on page 40 gets a
card that describes pages 1 to 10 (truncation). The fix is to split long books into chapters and
write a card per chapter.

Finally, the cards must be compared fairly. If some cards are written in large handwriting and
others small, a careless comparison that measures "how much ink matches" favors the large ones.
Rewriting every card at the same size first (normalization) makes the comparison about content
only.

Where the analogy breaks down: a real card is a list of 384 numbers, not a sentence, and no
single number means anything on its own. The "reading only the first pages" limit is measured in
tokens, not pages, and it is fixed by the model's design, not by laziness.

## Where You've Seen This

Every help-center search box, "related articles" panel, and RAG chatbot runs a nightly or
on-change job that embeds new and edited documents and writes the vectors to an index.
E-commerce sites embed product titles and descriptions so that "warm jacket for hiking" finds
"insulated down parka". The cost of that job (GPU hours, or tokens billed by a hosted embedding
API) and the size of the resulting index are line items that engineering teams budget for, which
is why batching, caching, and compact storage matter.

## How It Actually Works

### The problem: embedding at scale has hidden costs and silent failures

Embedding twelve messages, as 03.02 did, hides everything that goes wrong at scale. Here the
course corpus is 30 company documents split into 332 passages. Step 2 of `main.py` embeds them
in 5,086 ms on a 4-core CPU, about 65 passages per second. A help center with 100,000 passages
would take about 25 minutes at that rate, and repeating that work on every deploy is waste.
The vectors also have to live somewhere: 10 million of them take 14.3 GiB as float32. And one
failure is completely silent: the model reads only the first 256 tokens of each text, so in
step 8 a 330-word text gets exactly the same vector whether or not 309 extra words are appended
after it. Nothing warns you. A search for anything in those 309 words cannot find it.

This lesson works through each of these: what the model does to a text, how batching affects
speed, how much memory vectors take, how to cache them, how to detect truncation, why
normalization matters, and how to choose a model.

### Intuition, built step by step: from text to a unit vector

**Step 1: tokens.** The tokenizer (03.01) splits the text into **tokens**, sub-word pieces from
a fixed vocabulary, and adds two special tokens: `[CLS]` at the start and `[SEP]` at the end.

**Step 2: one vector per token.** An **encoder** is a Transformer (03.05) that reads all tokens
at once, with attention in both directions (03.04), and outputs one vector per token. Each
token's output vector has absorbed information from the whole text. For `all-MiniLM-L6-v2` each
token vector has 384 numbers.

**Step 3: one vector per text.** **Mean pooling** averages the token vectors position by
position, giving one 384-number vector regardless of text length.

**Step 4: unit length.** **Normalization** divides that vector by its length, so it has length
1. Then a dot product between two such vectors is their cosine similarity (03.02).

```mermaid
flowchart LR
    T["passage text"] --> TK["tokenizer<br/>[CLS] ... [SEP]<br/>cut at 256 tokens"]
    TK --> ENC["encoder: 6 Transformer layers<br/>one 384-d vector per token"]
    ENC --> MP["mean pooling<br/>skip padding tokens"]
    MP --> NO["normalize to length 1"]
    NO --> V["one row of the (n, 384) float32 matrix"]
```

*What to notice:* the cut at 256 tokens happens at the very first stage, before the model sees
anything, so no later stage can recover the dropped text.

An **embedding model**, in this course and in most production retrieval systems, is that whole
pipeline: tokenizer, encoder, pooling, and normalization, shipped together. sentence-transformers
stores the pipeline as a list of modules. For `all-MiniLM-L6-v2` the last module is a
normalization layer, which matters in step 5 below.

### Precise definition: mean pooling with a mask

When several texts are processed together (a **batch**), they must form one rectangular tensor,
so shorter texts are filled up to the longest one with **padding tokens**. An **attention mask**
marks real tokens with 1 and padding with 0. For one text with L positions (real plus padding),
token output vectors h₁ … h_L (each with d numbers) and mask values m₁ … m_L:

e = (m₁h₁ + m₂h₂ + … + m_L h_L) / (m₁ + m₂ + … + m_L)

ê = e / ‖e‖

- h_i is the encoder's output vector for position i, shape (d,).
- m_i is 1 for a real token and 0 for padding, so padding contributes nothing to the sum.
- The denominator counts real tokens only, so the result is the average over real tokens.
- ‖e‖ is the length of e (square root of the sum of its squared entries). Dividing by it gives a unit vector ê with the same direction.

In NumPy, for a batch with token outputs `H` of shape (batch, L, d) and mask `M` of shape (batch, L):

```python
summed = (H * M[:, :, None]).sum(axis=1)  # (batch, d)
mean = summed / M.sum(axis=1, keepdims=True)  # divide by real-token counts
unit = mean / np.linalg.norm(mean, axis=1, keepdims=True)
```

### Worked example by hand: pooling with padding

Text A has 2 real tokens and sits in a batch whose longest text has 4 tokens, so it gets 2
padding positions. Use 2-d vectors to keep the arithmetic small:

| position | token vector | mask |
|---|---|---|
| 1 | [1, 3] | 1 |
| 2 | [3, 1] | 1 |
| 3 (padding) | [0, 4] | 0 |
| 4 (padding) | [0, 4] | 0 |

**With the mask:** sum of real tokens = [1 + 3, 3 + 1] = [4, 4]; divide by 2 real tokens:
e = [2, 2]. Length = √(4 + 4) = √8 = 2.828. Unit vector = [2/2.828, 2/2.828] = [0.707, 0.707].

**Without the mask (a bug):** sum of all four = [4, 12]; divide by 4: [1, 3]. Length =
√(1 + 9) = √10 = 3.162. Unit vector = [0.316, 0.949]. Its cosine with the correct vector is
0.707 × 0.316 + 0.707 × 0.949 = 0.894, not 1. The same text would get a different vector
depending on which other texts happened to share its batch. Libraries apply the mask for you;
the example shows why it exists, and why hand-rolled pooling code is a place to look when
vectors are not reproducible.

### Batching, and why it gave 1.0x here

A **batch** is a list of texts sent through the model in one call. Batching helps when each call
has fixed overhead that the batch shares, or when the hardware has idle parallel capacity that
more rows can fill. Step 3 measured both strategies on 64 passages:

| strategy | total ms | ms per text |
|---|---|---|
| batch of 1 (64 calls) | 1019.6 | 15.93 |
| batch of 64 (1 call) | 991.9 | 15.50 |

The speedup was 1.0x (precisely 1019.6 / 991.9 = 1.03). That is an honest result for this
machine, and the reasons are worth understanding:

- **The CPU was already busy with one text.** A passage of ~100 tokens turns each layer into matrix multiplications with ~100 rows and 384 or more columns. That is enough work to keep 4 CPU cores occupied. Adding more rows adds proportionally more arithmetic, so time grows with the number of texts. This is what **compute-bound** means: the time goes into arithmetic, not into waiting.
- **Fixed overhead was small.** The difference per text was 15.93 − 15.50 = 0.43 ms. That is the cost of one Python call, tokenizer setup, and launching the network, paid 64 times instead of once. Against 15.5 ms of real compute per text, it barely shows.
- **Padding costs work.** In a batch, every text is padded to the longest one, and the model computes over padding too. sentence-transformers sorts texts by length before batching to reduce this, and processes them in internal chunks (32 texts by default), but a batch never does less arithmetic than the texts would alone.

On a **GPU** the picture is different. A GPU has thousands of arithmetic units, and one short text
cannot occupy them, so batching typically gives a large speedup there. With a **hosted embedding
API**, each request pays a network round trip, and APIs accept a list of inputs per request, so
batching cuts the number of round trips. Neither case was measured in this lesson's CI run; run
Experiment 1 on your own hardware to see your number. The general rule holds: always send
batches, then measure whether a bigger batch still helps.

### Memory: n × d × bytes

A dense embedding matrix has n rows (one per passage) and d columns (the model's dimension).
Each number takes b bytes, so the matrix takes **n × d × b bytes**. float32 uses b = 4.

For this corpus: 332 × 384 × 4 = 509,952 bytes, the exact value step 6 prints. Dividing by
2²⁰ = 1,048,576 gives 0.49 MiB.

| corpus | vectors | float32 (4 B) | float16 (2 B) | int8 (1 B) | binary (1 bit) |
|---|---|---|---|---|---|
| this corpus | 332 | 0.5 MiB | 0.2 MiB | 0.1 MiB | 0.015 MiB |
| a help center | 100,000 | 146.5 MiB | 73.2 MiB | 36.6 MiB | 4.6 MiB |
| a large product catalog | 10,000,000 | 14,648.4 MiB | 7,324.2 MiB | 3,662.1 MiB | 457.8 MiB |

The first four columns match step 6; the binary column is computed the same way with b = 1/8
(exercise 1 asks you to support it). Check one: 10,000,000 × 384 × 4 = 15,360,000,000 bytes,
divided by 1,048,576 = 14,648.4 MiB, or 14.3 GiB. That must fit in RAM for fast search, before
any index overhead (05.03) and before copies made during rebuilds. Doubling d (a 768-dimension
model) doubles every number in the table.

### Quantization intuition: fewer bytes per number

**Quantization** stores each number with fewer bits, accepting a small rounding error.

- **float16** keeps the floating-point format with about 3 significant decimal digits instead of about 7. The relative error per number is at most about 0.05%. Rankings almost never change. Memory halves.
- **int8 (scalar quantization)** maps a range of real values onto the 255 integers −127 … 127. Pick a scale s = (largest absolute value) / 127, store round(x / s), and reconstruct with q × s.
- **binary** keeps only the sign of each number (1 bit). Memory drops 32x versus float32. It is used as a fast first pass, with the shortlist re-scored on full vectors.

Worked int8 example with the first six numbers of vector #0 from step 2 (rounded to 3 decimals:
−0.077, −0.026, 0.073, 0.023, 0.071, 0.003), assuming all values lie within ±0.2, so
s = 0.2 / 127 = 0.0015748:

| x | x / s | stored q | q × s | error |
|---|---|---|---|---|
| −0.077 | −48.9 | −49 | −0.07717 | 0.00017 |
| −0.026 | −16.5 | −17 | −0.02677 | 0.00077 |
| 0.073 | 46.4 | 46 | 0.07244 | 0.00056 |
| 0.023 | 14.6 | 15 | 0.02362 | 0.00062 |
| 0.071 | 45.1 | 45 | 0.07087 | 0.00013 |
| 0.003 | 1.9 | 2 | 0.00315 | 0.00015 |

Rounding to the nearest integer means every error is at most s / 2 = 0.00079. Each error is small
compared with the values, and errors in different dimensions partly cancel inside a dot product
of 384 terms. That is why int8 vectors usually rank almost as well as float32 at a quarter of the
memory. The cost is that scores shift slightly, so pairs whose scores were nearly tied can swap
places. Measure recall (05.02) before and after quantizing.

### Caching embeddings

Embeddings are deterministic: the same model, the same model version, the same preprocessing, and
the same text give the same vector. That makes them safe to cache, and step 7 shows why it is
worth it: the first call took 5,069.6 ms (MISS), the second 0.4 ms (HIT).

The cache key must cover everything that changes the output. `cache_path()` hashes the model name
and then every text in order with SHA-256, putting a zero byte between texts. The zero byte stops
`["ab", "c"]` and `["a", "bc"]` from producing the same key. Edit one character of one passage,
or switch models, and the key changes, so a stale matrix is never loaded. The file name printed
in step 7, `sentence-transformers_all-MiniLM-L6-v2-f3fe395369468e39.npy`, is the model name plus
the first 16 hex digits of that hash.

```mermaid
sequenceDiagram
    participant App
    participant Cache as Cache (key = hash of model + text)
    participant Model as Embedding model
    App->>Cache: get(model, texts)
    Cache-->>App: hits for texts seen before
    App->>Model: embed(only the misses, one batch)
    Model-->>App: new vectors
    App->>Cache: store new vectors under their keys
```

*What to notice:* the model is called once, with only the texts the cache has never seen, which is
the design exercise 3 asks you to build.

`main.py` caches the whole corpus as one file, which is all-or-nothing: change one passage and
the whole corpus is re-embedded. A per-text cache, keyed on `sha256(model + "\n" + text)` as in
exercise 3, re-embeds only what changed. Production pipelines usually store the per-text key
next to the vector in the database for the same reason.

Two rules follow from "the key must cover everything":

- **Include anything that changes the vector:** the model name and revision, any prefix you add (see below), and truncation or chunking settings.
- **Never mix models.** Vectors from two models, or two versions of one model, live in unrelated spaces. A dot product between them is a number with no meaning. When you change models, re-embed the whole corpus into a new index and switch over once it is complete, the way you would migrate a table to a new schema.

### Maximum sequence length: silent truncation

Every encoder has a **maximum sequence length**, the largest number of tokens it accepts. For
`all-MiniLM-L6-v2` it is 256 tokens, including `[CLS]` and `[SEP]`. Longer input is cut at the
tokenizer and the rest is discarded. The library may log a warning when you tokenize long text
yourself, but `encode()` itself just returns a vector.

Step 8 builds a "head" text of 330 words (431 tokens) from the first passages, and a "tail" text
of 309 words from the middle of the corpus. Then it compares the head's vector with two others:

| text compared with the head | cosine | why |
|---|---|---|
| head + 309 other words appended | 1.0000 | The head alone is already longer than 256 tokens, so the model sees only the head's first 254 content tokens in both cases. The appended words never reach it. Identical input, identical vector. |
| 309 other words + head | 0.6214 | Now the first 256 tokens all come from the tail (309 words is more than 254 tokens). The model never sees any of the head. 0.6214 is simply the similarity between two different stretches of company documentation. |

Even the head text is truncated: 431 − 256 = 175 of its tokens are dropped, so its vector
describes roughly its first 195 of 330 words (330 × 254 / 429 ≈ 195). The practical rule: split
documents into chunks shorter than the model's limit before embedding. `common/docs.py` already
splits passages at 120 words, and 06.02 compares chunking strategies properly.

### Normalization, and why raw dot products favor long passages

For unit vectors, the dot product equals the cosine. For vectors of different lengths, the dot
product is cosine × ‖a‖ × ‖b‖, so a long vector scores higher against everything.

Step 5 first asks the encoder for raw vectors with `normalize_embeddings=False` and prints raw
norms of 1.000 / 1.000. That is because `all-MiniLM-L6-v2`'s pipeline ends with its own
normalization layer, so its vectors are unit length either way. Many other models and some hosted
APIs do not normalize, and their vector lengths differ from text to text.

To show what happens then, step 5 simulates an unnormalized model: it multiplies each passage's
unit vector by that passage's word count, so a 200-word passage gets a vector 200 units long.
Then it ranks the passages for the query "How long do I have to send back a jacket I never
wore?" two ways:

- **cosine (normalized):** normalizing the scaled vectors removes the word-count factor, so this is the true cosine ranking.
- **raw dot product:** score = cosine × word count.

| rank | cosine (normalized) | words | raw dot product | words |
|---|---|---|---|---|
| 1 | care-guide-down-jacket.md, Storage | 44 | warranty-policy.md, Common claim examples | 202 |
| 2 | faq.html, How long do I have to return | 37 | holiday-returns-2026.md, Examples | 143 |
| 3 | holiday-returns-2026.md, Examples | 143 | care-guide-down-jacket.md, Cleaning | 112 |

The mean length of the top 3 doubles, from 75 words to 152. The raw dot product puts a 202-word
warranty passage first, even though it is not about returns, because its length multiplies its
modest cosine. A small calculation shows the mechanism: a 40-word passage with cosine 0.60 scores
0.60 × 40 = 24, and a 200-word passage with cosine 0.45 scores 0.45 × 200 = 90. The less relevant
passage wins by almost 4x.

The cosine column has its own problem: its top hit is a jacket *storage* guide, which shares the
words "jacket" and "long" with the query but does not answer it. That is a retrieval-quality
issue, not a normalization issue, and 05.02 measures it. The fix for the length bias is simple:
normalize every vector once when you store it, and normalize the query too. `main.py` and the
course embedder do both.

### Choosing an embedding model

There is no best model, only the best fit for your corpus and constraints. Compare on:

- **Dimension (d).** Memory and search time grow linearly with d. 384 dimensions (this model) is small; 768 and 1,024 are common; some hosted models go to several thousand. Bigger usually ranks better, not always enough to pay for itself.
- **Maximum sequence length.** 256 tokens here. Longer limits let you use bigger chunks, but one vector for a long text blurs several topics together, so chunking still matters.
- **Language.** An English-only model gives poor vectors for German or Japanese text. Use a multilingual model if your users or documents are not all English.
- **Domain.** A model trained on web text may not know your product codes, legal terms, or internal names. Test on your own data.
- **Benchmarks.** **MTEB** (Massive Text Embedding Benchmark) scores models on dozens of tasks; its retrieval tasks are the relevant ones for search. Use it to build a shortlist, then decide with your own golden questions (05.02), because benchmark data is not your data.
- **Cost and hosting.** A local model costs CPU or GPU time and nothing per call. A hosted API costs money per token and adds network latency, but needs no hardware. You also pay again every time you re-embed the corpus.

### Asymmetric models: query and passage prefixes

A question ("how long do I have to return a jacket?") is short and a passage that answers it is
long and phrased differently. Some models are trained **asymmetrically**: they expect a marker
prefix telling them which side a text is on, for example `query: ` and `passage: ` for the E5
family, or `search_query: ` and `search_document: ` for `nomic-embed-text`. The exact strings
are on each model's card. Leave them out, or use the query prefix on documents, and retrieval
quality drops without any error. `all-MiniLM-L6-v2` is **symmetric**: queries and passages are
embedded the same way, with no prefix. If you use a prefix, it is part of the input, so it must
be part of your cache key.

### Why it is designed this way

- **Why mean pooling and not just the `[CLS]` vector?** Some models use the first token's vector as the text vector. Sentence-transformer models trained with mean pooling produced better sentence vectors in their authors' experiments, and averaging uses every token's information.
- **Why normalize inside the pipeline?** Normalizing once at write time makes every later comparison one dot product, which is the fastest operation the hardware has, and removes length bias for good.
- **Why float32 by default?** It is what NumPy, FAISS, and vector databases expect, and it is precise enough that rounding never matters. float16 and int8 are optimizations to apply after you have measured that they do not hurt recall.
- **Why a fixed maximum length?** Attention compares every token with every other, so cost grows with the square of the length, and the model was trained only on texts up to that length.

### Variants and related ideas

- **Matryoshka embeddings** are trained so that the first 128 or 256 numbers already work as a smaller embedding; you can cut d after the fact.
- **Hosted embedding APIs** return vectors over HTTP; batching, caching, and the never-mix rule apply the same way, plus rate limits (04.06).
- **Ollama embedding models** such as `nomic-embed-text` (768 dimensions) run locally behind the same Ollama server as your chat model. Step 9 compares one.
- **Product quantization and binary codes** compress vectors much further than int8; 05.03 introduces them as part of approximate search.

### Failure modes and limits

- **Silent truncation.** Recognise it by long documents that never show up in search for terms that appear late in them. Check token counts against `max_seq_length`.
- **Mixed vector spaces.** Recognise it by nonsense rankings after a model upgrade that re-embedded only new documents. Fix by re-embedding everything.
- **Stale cache.** A cache keyed only on document ID serves old vectors after an edit. Key on a hash of the content.
- **Missing prefixes.** Recognise it by retrieval quality well below the model's published scores.
- **Length bias.** Recognise it by long passages dominating every result list. Normalize.
- **Assuming batching always helps.** On a busy CPU it may give about 1.0x, as here. Measure.

### Check your understanding

1. How much memory do 2,000,000 vectors of 768 dimensions take as float32, and as int8?

<details><summary>Answer</summary>

float32: 2,000,000 × 768 × 4 = 6,144,000,000 bytes, which is 5,859.4 MiB (5.7 GiB). int8: a quarter of that, 1,536,000,000 bytes or 1,464.8 MiB.

</details>

2. Why was "head + 309 other words" identical (cosine 1.0000) to the head alone, while "309 other words + head" was only 0.6214?

<details><summary>Answer</summary>

The model keeps only the first 256 tokens. The head alone is 431 tokens, so in both "head" and "head + tail" the model sees the same first 256 tokens of the head and outputs the same vector. In "tail + head", the first 256 tokens are all tail, so the model never sees the head at all, and the score is just the similarity of two different texts.

</details>

3. Step 5 printed raw norms of 1.000 even with `normalize_embeddings=False`. Why, and how did the lesson still show length bias?

<details><summary>Answer</summary>

`all-MiniLM-L6-v2`'s pipeline ends with its own normalization layer, so its output is unit length regardless of the flag. The lesson simulated an unnormalized model by multiplying each unit vector by its passage's word count, so raw dot products became cosine × word count and favored long passages (mean 152 words in the top 3 versus 75 by cosine).

</details>

4. You upgrade from model v1 to v2 and embed only new documents with v2. What goes wrong?

<details><summary>Answer</summary>

Old documents have v1 vectors and the query has a v2 vector. The two models' spaces are unrelated, so scores between v2 queries and v1 documents are meaningless, and old documents rank essentially at random. Re-embed the whole corpus with v2 into a new index, then switch.

</details>

5. Batching gave 1.0x on the 4-core CPU. Name a setting where you would expect a large speedup, and why.

<details><summary>Answer</summary>

A GPU, because one short text cannot keep thousands of arithmetic units busy and a batch fills them. Or a hosted API, because each request pays a network round trip and one request with many inputs pays it once.

</details>

## Code Walkthrough

- `embed_matrix()` turns the embedder's list of lists into an (n, d) float32 NumPy array, the format vector stores use.
- Step 3 times `embedder.embed([text])` 64 times against one `embedder.embed(sample)` call.
- Step 4 checks `np.linalg.norm(vectors, axis=1)`; the course embedder passes `normalize_embeddings=True`.
- Step 5 reaches into `embedder._encoder` for raw vectors, then builds `unnormalized = vectors * words[:, None]` to simulate a length-dependent model and compares `normalize(unnormalized) @ query` with `unnormalized @ query`.
- `cache_path()` builds the key: SHA-256 of the model name, then a zero byte and each text. `load_or_embed()` loads the `.npy` file on a hit and embeds and saves on a miss.
- `long_text()` joins consecutive passages until a word count is reached; step 8 embeds head, head + tail, and tail + head in one call and compares them.
- Step 9 runs only when `GENAI_PROVIDER` is `ollama`, and catches connection and missing-model errors so the lesson still finishes.

## Run It

```bash
uv run python modules/05-embeddings-vector-search/01-generating-embeddings/main.py
```

Step 9 needs the Ollama embedding model. In the CI run it was skipped because the model had not
been pulled. To enable it:

```bash
ollama pull nomic-embed-text
```

Output (captured in CI on a 4-core CPU; trimmed, your timings will differ):

```text
[Step 1] Load the company passages and the embedding model
------------------------------------------------------------------------
  documents                    30
  passages                     332
  model                        sentence-transformers/all-MiniLM-L6-v2

[Step 2] Embed every passage
------------------------------------------------------------------------
  matrix shape (n, d)          (332, 384)
  dimension reported by model  384
  time for all passages        5086 ms (65 passages/s)
...

[Step 3] Batching: 1 text per call vs 64 texts per call
------------------------------------------------------------------------
  strategy     calls  total ms  ms per text
  -----------  -----  --------  -----------
  batch of 1   64     1019.6    15.93
  batch of 64  1      991.9     15.50
  speedup from batching        1.0x

[Step 4] Are the vectors unit length?
------------------------------------------------------------------------
  norm min / mean / max        1.0000 / 1.0000 / 1.0000
  all within 1e-3 of 1.0       True

[Step 5] Why normalization matters
------------------------------------------------------------------------
  raw norms, min / max         1.000 / 1.000
  query                        How long do I have to send back a jacket I never wore?
  rank  cosine (normalized)                       words  raw dot product                           words
  ----  ----------------------------------------  -----  ----------------------------------------  -----
  1     care-guide-down-jacket.md | Storage       44     warranty-policy.md | Common claim exampl  202
  2     faq.html | How long do I have to return   37     holiday-returns-2026.md | Examples        143
  3     holiday-returns-2026.md | Examples        143    care-guide-down-jacket.md | Cleaning      112
  mean words, top-3 cosine / dot 75 / 152

[Step 6] Memory: n x d x 4 bytes (float32)
------------------------------------------------------------------------
  corpus                   vectors     float32       float16      int8
  -----------------------  ----------  ------------  -----------  -----------
  this corpus              332         0.5 MiB       0.2 MiB      0.1 MiB
  a help center            100,000     146.5 MiB     73.2 MiB     36.6 MiB
  a large product catalog  10,000,000  14,648.4 MiB  7,324.2 MiB  3,662.1 MiB
  this matrix in memory        509,952 bytes = 332 x 384 x 4

[Step 7] Cache embeddings to disk
------------------------------------------------------------------------
  call 1                       MISS 5069.6 ms  shape (332, 384)
  call 2                       HIT  0.4 ms  shape (332, 384)
  cache file                   sentence-transformers_all-MiniLM-L6-v2-f3fe395369468e39.npy
  cached == fresh              True

[Step 8] Maximum sequence length: the tail is silently cut off
------------------------------------------------------------------------
  max_seq_length (tokens)      256
  tokens in the head text      431
  words: head / tail           330 / 309
  text compared with the head      cosine
  -------------------------------  ------
  head + 309 other words appended  1.0000
  309 other words + head           0.6214
  ~1.0 means the appended words never reached the model. Chunk long documents (06.02).

[Step 9] Optional: an Ollama embedding model
------------------------------------------------------------------------
  skipped                      Ollama embeddings unavailable: model 'nomic-embed-text' not found (status code: 404)
```

## Experiment

1. Change `BATCH_SIZE` to 8, 16, and 128 and rerun step 3. On a laptop with a GPU (or Apple silicon), compare the speedup with the 1.0x above.
2. Set `GENAI_EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2` (768 dimensions). Watch the memory table double, the embedding time grow, and the cache file name change.
3. Edit one sentence in any file under `data/company-docs/`, rerun, and confirm step 7 reports a MISS on the first call. Undo the edit and confirm the old cache file is used again.
4. Set `LONG_TEXT_WORDS = 100` so the head fits within 256 tokens. Does "head + other words" still score 1.0000? Why not?
5. Pull `nomic-embed-text` and compare its dimension, time, and norms in step 9 with the sentence-transformers model.

## Exercises

Open `exercises.py`.

1. **Easy:** `bytes_needed(n, d, dtype)` for float64, float32, float16, int8, and binary (rounded up to whole bytes).
2. **Medium:** `batched(texts, size)` as a generator, and `embed_in_batches()` that makes one `embed()` call per batch and keeps order.
3. **Hard:** `EmbeddingCache`, keyed on `sha256(f"{model}\n{text}")`, that sends only distinct uncached texts to the model in one call and counts hits and misses.

```bash
uv run pytest modules/05-embeddings-vector-search/01-generating-embeddings --target=exercises
```

## Common Pitfalls

- **Embedding documents longer than the model's limit.** The vector describes only the start. Check `max_seq_length` and chunk first.
- **Caching by document ID instead of content hash.** Edits never reach the index.
- **Leaving the model name out of the cache key.** After a model change, old vectors are served as if they belonged to the new model.
- **Mixing vectors from two models in one index.** Scores between them mean nothing, and no error is raised.
- **Forgetting the query or passage prefix an asymmetric model needs.** Quality drops quietly.
- **Storing float64.** NumPy's default float type doubles memory over float32 for no ranking benefit. Convert with `dtype=np.float32`.
- **Benchmarking batching once on one machine and generalizing.** 1.0x on a busy CPU says nothing about a GPU or a hosted API.

## Industry Reality Check

- **Established:** batch embedding jobs, content-hash caches, float32 storage, re-embedding on model change, and chunking to fit the model's maximum length.
- **Emerging:** int8 and binary storage with re-scoring, Matryoshka models that let you choose d at query time, and very long-context embedding models.
- **Likely hype:** "a bigger leaderboard score means better search for you." Benchmark rankings often reorder on a specific company's data. Measure on your own golden questions.

## Key Takeaways

- An embedding model is a pipeline: tokenize (cut at the maximum length), encode, mean-pool over real tokens, normalize.
- Memory is n × d × bytes: 10 million 384-d float32 vectors take 14.3 GiB; int8 takes a quarter.
- Cache on a hash of model plus text, re-embed everything when the model changes, never mix models.
- Text past the maximum sequence length is dropped silently: chunk before you embed.
- Normalize vectors; raw dot products let long passages win (mean top-3 length 152 vs 75 words here).

## Go Deeper

- 🛠 **Sentence Transformers documentation**, SBERT.net (Intermediate). Pooling, normalization, maximum sequence length, and the list of pretrained models with their sizes. [sbert.net](https://www.sbert.net/)
- 📄 **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks**, Reimers and Gurevych, 2019 (Advanced). Where mean pooling over a Transformer for sentence vectors comes from, with the comparisons against other pooling choices. [arxiv.org](https://arxiv.org/abs/1908.10084)
- 📄 **MTEB: Massive Text Embedding Benchmark**, Muennighoff et al., 2022 (Intermediate). How embedding models are compared across many tasks, and why no single model wins everywhere. [arxiv.org](https://arxiv.org/abs/2210.07316)
- 🛠 **MTEB Leaderboard**, Hugging Face (Beginner). Current scores, dimensions, and maximum lengths of embedding models, useful for building a shortlist. [huggingface.co](https://huggingface.co/spaces/mteb/leaderboard)

## Next

[05.02 — Brute-Force Semantic Search](../02-brute-force-search/README.md)
