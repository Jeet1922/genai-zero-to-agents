# 06.02 — Chunking Strategies, Measured
> Prerequisites: [06.01](../01-rag-from-scratch/README.md) | Time: 1.5 h | Requires: local
> Library versions: sentence-transformers 6.3.0, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Explain the two opposing forces behind chunk size: small chunks lack context, large chunks dilute their embedding and get truncated.
2. Implement five chunkers (fixed, fixed with overlap, sentence packing, heading-aware with breadcrumbs, recursive) and predict by hand what each produces on a short document.
3. Compute how many chunks overlap adds and why.
4. Tell a document-level hit from an evidence hit, and explain why the second is the one that predicts answer quality.
5. Read a chunking results table honestly, including differences too small to trust, and pick a configuration for your own corpus.

## Connecting to What You Know

Chunking is page size for a search index. A database stores rows in fixed-size pages, and a
query reads whole pages: pages that are too small mean many reads, pages that are too big mean
reading data you do not need. A RAG index stores chunks, and a query retrieves whole chunks:
too small and the answer is split across several, too big and each chunk is about many things
at once. The other half of the comparison is text processing you have done before: splitting a
log or a CSV on the wrong delimiter gives you broken records. Chunking on the wrong boundary
gives you broken facts. 06.01 used one chunker (120-word windows with 20 words of overlap)
without asking whether it was a good one. This lesson measures five.

## The Big Idea (Plain English)

Imagine cutting a company handbook into index cards so that a librarian can hand you the right
card for any question. Cut by ruler, every 10 centimetres, and many cards start or end in the
middle of a sentence. The card that says "...are covered for 5 years" no longer says *what* is
covered. Cut far bigger cards and each one covers five topics, so the card's one-line summary
in the catalogue (the embedding) is vague, and the librarian cannot tell which card is about
your question.

Better cutters respect the text. One cuts only at the end of sentences. One cuts at section
headings and writes the section's title at the top of every card, so even a card holding only a
table row says "Warranty Policy > Coverage periods by product". One tries to cut at chapter
breaks first, then paragraph breaks, then sentence ends, and only cuts mid-sentence as a last
resort. Overlap is a cheap trick on top: repeat the last few lines of each card at the top of
the next, so a sentence cut by the ruler is whole on one of the two.

How do you know which cutter is best? You take questions with known answers, look at which
cards the librarian hands back, and check whether the actual answer sentence is on one of them.
That is the "evidence hit" this lesson measures.

Where the analogy breaks down: the catalogue summary is not written by someone who reads the
card. It is a fixed-length vector computed by a model that stops reading after about 190 words,
so on a long card the summary ignores the bottom entirely. And "the best cutter" depends on the
documents and the embedding model: a rule that wins on this handbook may lose on yours.

## Where You've Seen This

- **RAG frameworks** ship text splitters as a core component; the "recursive character splitter" with paragraph, line, sentence, and word separators is the default in several of them.
- **Documentation search** on developer portals usually indexes one chunk per section, with the page title and heading path attached, because docs are already organised by headings.
- **Legal and contract tools** split by clause numbering, because a clause is the unit a lawyer cites.
- **Enterprise search products** expose chunk size and overlap as tuning knobs in their ingestion settings, usually measured in tokens.

## How It Actually Works

### The problem: two forces pull chunk size in opposite directions

**Too small: missing context.** The warranty policy has a table row "Ridgeline 2P Tent |
HP-TENT-2P | Lifetime | Poles covered for 5 years". As a chunk on its own, that row never says
the word "warranty". A question like "Is my tent covered by the warranty?" may rank it below a
paragraph that talks about warranties in general. Small chunks also cut facts in half: a
60-word window ends wherever word 60 falls.

**Too large: dilution and truncation.** An embedding model produces one vector per text no
matter how long the text is. all-MiniLM-L6-v2 computes a vector for every token and averages
them (**mean pooling**), so a chunk about four topics gets a vector somewhere between the four.
And, as 05.01 showed, the model reads at most 256 tokens. At about 1.33 tokens per word, that
is roughly 190 words. A 250-word chunk is about 333 tokens, so its last 60 or so words never
reach the vector at all, even though they are still pasted into the LLM's prompt.

A toy calculation shows dilution. Pretend embeddings have two dimensions, "returns" and
"shipping". A returns sentence is [1, 0], a shipping sentence is [0, 1], and the question is
[1, 0]. Treat the chunk vector as the average of its sentence vectors (a simplification of
mean pooling, which averages token vectors):

| chunk contents | average vector | length | cosine with question |
|---|---|---|---|
| 1 returns sentence | [1, 0] | 1.000 | 1.000 |
| 1 returns + 1 shipping | [0.5, 0.5] | 0.707 | 0.5 / 0.707 = 0.707 |
| 1 returns + 3 shipping | [0.25, 0.75] | 0.791 | 0.25 / 0.791 = 0.316 |

The same answer sentence scores 1.0, 0.71, or 0.32 depending only on what else shares its chunk.
06.01 met this for real: its FAQ chunk mixed shipping and returns and ranked fourth.

### Intuition, built step by step

All five strategies are combinations of three ideas: **where a chunk may end** (anywhere, at a
sentence end, at a paragraph or section end), **whether neighbours overlap**, and **whether
the chunk carries a label** saying where it came from. The size limit is in words here; most
production tools count tokens, which works the same way with a different unit.

```mermaid
flowchart TD
    T["document text"] --> F["fixed: cut every s words"]
    F --> FO["fixed+overlap: next window starts s - o words later"]
    T --> SP["split into sentences (regex)"] --> SPP["sentences: pack whole sentences up to s"]
    T --> H["split into sections at headings"] --> HP["headings: pack paragraphs per section,<br/>prefix 'Title > Section: '"]
    T --> R["recursive: split on blank line, then line,<br/>then '. ', then space, only where still too long"] --> RP["merge small pieces back up to s"]
```

*What to notice:* only the fixed strategies ignore the text; the other three choose a boundary
the text already has, and only the heading-aware one adds information that was not in the
chunk.

1. **Fixed size** (`fixed_size`): take words 0 to s − 1, then s to 2s − 1, and so on. Simple and predictable, blind to sentences, tables, and headings.
2. **Fixed with overlap** (`fixed_overlap`): the same windows, but each starts s − o words after the previous one, with o = 20% of s here. A fact cut by one boundary is whole in the neighbour, at the cost of more chunks.
3. **Sentence packing** (`sentence_packed`): split into sentences with a regular expression, then greedily add whole sentences to the current chunk until the next one would exceed s words. A sentence longer than s alone is cut into windows.
4. **Heading-aware with breadcrumbs** (`heading_aware`): split the Markdown into sections at headings, pack whole paragraphs inside each section (never across sections), and prefix every chunk with a **breadcrumb**, the path of headings above it: "Warranty Policy > Coverage periods by product: ...". The breadcrumb does not count toward s.
5. **Recursive** (`recursive_split`): if the text fits in s words, keep it. Otherwise split on the coarsest separator present (blank line, then line break, then ". ", then space), recurse into any piece that is still too long, and finally merge neighbouring small pieces back up to s with `pack()`.

The sentence splitter is a rule of thumb: a sentence ends at `.`, `!`, or `?` followed by
whitespace and then an uppercase letter, digit, or quote. That keeps "$0.70" and "e.g. a towel"
whole, and it splits each line separately, because in Markdown a line break usually means a new
list item, table row, or heading.

### Worked example by hand: one short document, five chunkers

The document (41 words when split on whitespace, counting the `#` and `##` markers as words):

```markdown
# Gift Cards

## Expiry

Gift cards never expire and carry no fees. A lost card can be replaced if you still have the receipt.

## Refunds

Gift cards cannot be exchanged for cash. Any unused balance stays on the card.
```

With s = 20 words (so o = int(20 × 0.2) = 4):

| strategy | chunks (word counts) | what the chunks are |
|---|---|---|
| fixed | 20, 20, 1 | "# Gift Cards ## Expiry Gift cards never expire ... can be replaced if" / "you still have the receipt. ## Refunds Gift cards cannot ... stays on the" / "card." |
| fixed+overlap | 20, 20, 9 | windows start at words 0, 16, 32: the second starts "can be replaced if you still have the receipt." and the third is "for cash. Any unused balance stays on the card." |
| sentences | 13, 14, 14 | "# Gift Cards ## Expiry Gift cards never expire and carry no fees." / "A lost card ... the receipt. ## Refunds" / "Gift cards cannot be exchanged for cash. Any unused balance stays on the card." |
| headings | 24, 18 | "Gift Cards > Expiry: Gift cards never expire ... the receipt." / "Gift Cards > Refunds: Gift cards cannot ... on the card." |
| recursive | 5, 20, 16 | "# Gift Cards ## Expiry" / the whole Expiry paragraph / "## Refunds Gift cards cannot ... on the card." |

Check each by hand:

- **fixed:** 41 words in windows of 20 give ⌈41 / 20⌉ = 3 chunks. The third holds the single word "card.", a useless chunk. The first chunk ends mid-sentence at "replaced if", so the receipt rule is split across chunks 1 and 2.
- **fixed+overlap:** stride 20 − 4 = 16, so windows start at 0, 16, 32 and the last ends at 41 (9 words). The overlap repairs the receipt rule: chunk 2 starts at "can be replaced if", four words before the old boundary, so "A lost card" is still cut but the whole condition "can be replaced if you still have the receipt" is together.
- **sentences:** the sentences are "# Gift Cards" (3 words), "## Expiry" (2), the fees sentence (8), the receipt sentence (12), "## Refunds" (2), the cash sentence (7), and the balance sentence (7). Packing: 3 + 2 + 8 = 13, adding 12 would make 25 > 20, so close. 12 + 2 = 14, adding 7 would make 21 > 20, so close. 7 + 7 = 14. Every sentence is whole, but the "## Refunds" heading ends up at the bottom of the Expiry chunk, a misleading label.
- **headings:** the Expiry section is one 20-word paragraph and fits exactly. The breadcrumb "Gift Cards > Expiry:" adds 4 words, giving 24. The Refunds section is 14 words + 4 = 18. Each chunk is about one topic and says so.
- **recursive:** the text (41 words) is too long, so split on blank lines into "# Gift Cards" (3), "## Expiry" (2), the Expiry paragraph (20), "## Refunds" (2), and the Refunds paragraph (14). All fit, so merge back up to 20: 3 + 2 = 5, adding 20 would exceed, close; 20 alone, adding 2 would exceed, close; 2 + 14 = 16. Paragraphs stay whole, but the headings are merged with whatever is next to them.

Step 2 of the run shows the same differences on the real warranty policy at s = 60: the fixed
chunk ends mid-sentence ("...and a"), the sentence and recursive chunks end at "how to file a
claim.", and the heading-aware first chunk is a 7-word chunk, "Warranty Policy: Last updated:
February 10, 2026". That short chunk is a real cost of section-respecting strategies: a
one-line paragraph before the first heading becomes its own tiny, nearly meaningless chunk.

### Precise definition: overlap math

For a document of n words, chunk size s, and overlap o (with 0 ≤ o < s), each window starts
s − o words after the previous one. The **stride** is s − o. Windows are generated until one
reaches the last word, so for n > s the number of chunks is:

chunks(n) = ⌈(n − o) / (s − o)⌉

- **n:** document length in words.
- **s:** chunk size in words. **o:** words shared with the previous chunk.
- **⌈x⌉:** round up to the next whole number.
- The formula counts how many strides it takes for a window's end to reach n.

Check it on the gift card example: ⌈(41 − 4) / 16⌉ = ⌈2.31⌉ = 3. And on 06.01's 250-word
example: ⌈(250 − 20) / 100⌉ = ⌈2.3⌉ = 3. Both match.

For long documents the count approaches n / (s − o), so overlap multiplies the number of chunks
by about s / (s − o). With o = 20% of s that is 1 / 0.8 = 1.25: 25% more chunks to embed, store,
and search. On this corpus the measured growth is smaller, because many documents are short and
the last window of each document is partial:

| size | fixed chunks | fixed+overlap chunks | ratio |
|---|---|---|---|
| 60 (o = 12) | 354 | 428 | 1.21 |
| 120 (o = 24) | 185 | 216 | 1.17 |
| 250 (o = 50) | 96 | 108 | 1.13 |

The guarantee overlap buys: any span of at most o + 1 words lies whole inside at least one
window. Facts longer than that can still be cut.

In NumPy terms nothing changes downstream: more chunks means a taller matrix.

```python
n, s, o = 20_217, 250, 50
approx_chunks = int(np.ceil((n - o) / (s - o)))  # 101 if the corpus were one document
```

### Two ways to score a chunker: document hit vs evidence hit

05.02 and 05.05 counted a retrieved passage as a hit when it came from one of the question's
source documents. That **document hit** is forgiving: any chunk of `returns-policy.md` counts
for a returns question, even a chunk about exchanges. It cannot tell a chunker that kept the
answer whole from one that cut it in half.

This lesson adds an **evidence hit**. Each golden question has a `source_quote`, the sentence
that answers it. `evidence_key()` normalizes the quote (lowercase, table pipes and `**` removed,
whitespace collapsed) and keeps its first 8 words. **evidence@5** is the share of questions
where one of the top 5 chunks, normalized the same way, contains that 8-word key. For q01 the
key is `unused items in their original condition can be`. A chunk that ends at "...original
condition" fails the check, because the key is cut.

Worked example with three questions:

| question | top-5 chunks contain a source document? | contain the 8-word key? |
|---|---|---|
| A | yes | yes |
| B | yes | no (the quote was split across two chunks) |
| C | no | no |

Document recall@5 = 2/3 = 0.67, evidence@5 = 1/3 = 0.33. The gap is exactly the case chunking
controls: B retrieved the right document and still handed the LLM an incomplete answer.

The evidence check has its own blind spot. It only recognizes the golden quote, so a chunk from
another document that states the same fact in other words does not count. Step 5 shows it: for
q27 both configurations ranked the water filter care guide first. That guide states the rule in
prose ("The housing is covered by the warranty for 2 years. Cartridges ... are not covered"),
but the golden quote is the warranty table row, so neither counts as an evidence hit at rank 1.

### Reading the real results

Step 4, on the 36 answerable golden questions (one question = 0.028 on every metric):

| strategy | size | chunks | mean words | recall@1 | recall@5 | MRR | evidence@5 |
|---|---|---|---|---|---|---|---|
| fixed | 60 | 354 | 57 | 0.67 | 0.86 | 0.76 | 0.64 |
| fixed | 120 | 185 | 109 | 0.67 | 0.89 | 0.74 | 0.64 |
| fixed | 250 | 96 | 211 | 0.72 | 0.86 | 0.79 | 0.75 |
| fixed+overlap | 60 | 428 | 58 | 0.69 | 0.86 | 0.78 | 0.58 |
| fixed+overlap | 120 | 216 | 114 | 0.61 | 0.89 | 0.71 | 0.75 |
| fixed+overlap | 250 | 108 | 223 | 0.72 | 0.89 | 0.79 | **0.83** |
| sentences | 60 | 394 | 51 | 0.67 | 0.86 | 0.78 | 0.64 |
| sentences | 120 | 189 | 107 | 0.64 | 0.89 | 0.75 | 0.72 |
| sentences | 250 | 96 | 211 | 0.67 | 0.86 | 0.77 | 0.75 |
| headings | 60 | 497 | 46 | 0.61 | **0.92** | 0.75 | 0.69 |
| headings | 120 | 335 | 64 | 0.58 | **0.92** | 0.73 | 0.81 |
| headings | 250 | 321 | 67 | 0.58 | **0.92** | 0.72 | 0.81 |
| recursive | 120 | 215 | 94 | 0.69 | 0.86 | 0.78 | 0.72 |

What the table says, and what it does not:

- **Document recall@5 barely moves** (0.86 to 0.92, which is 31 to 33 questions). Every chunker finds the right document for most questions. If you only measured this, chunking would look unimportant.
- **Evidence@5 moves a lot** (0.58 to 0.83, which is 21 to 30 questions). This is where chunking matters: whether the answer sentence arrives intact.
- **The selected best is fixed+overlap at 250 words** (evidence@5 0.83, 30 of 36; MRR 0.79). `best_of()` picks the most evidence hits, then the highest MRR, then the fewest chunks.
- **Bigger chunks win evidence partly by being bigger.** Five chunks of about 223 words hand the LLM roughly 1,100 words; five heading chunks of about 64 words hand it roughly 320. More text in the top 5 contains more quotes. And from about word 190 on, the embedder did not see the text it is being credited for: the quote was found by text matching, not by the vector. A fair comparison holds the context budget constant (Experiment 2).
- **headings/120 is the efficient choice.** It reaches 0.81 (29 of 36), one question behind the best, with about a third of the context, and it has the best document recall@5 (0.92). Its weak spot is recall@1 (0.58, the lowest): with 335 short chunks, several chunks of a wrong document that share title words can outrank the right one at position 1. That explanation is plausible but this run does not test it.
- **headings at 120 and 250 are nearly identical** (335 vs 321 chunks, mean 64 vs 67 words). Most sections are shorter than 120 words, so the size limit rarely binds. The section structure decides the chunk size, not s.
- **Overlap helped at 120 and 250 and hurt at 60** (0.75 vs 0.64 at 120, 0.83 vs 0.75 at 250, 0.58 vs 0.64 at 60). A likely reason at 60: neighbouring overlapping chunks are near-duplicates, so two of them can take two of the five slots. Not measured here.
- **Small differences are noise.** recall@1 of 0.61 vs 0.67 is 22 vs 24 questions. With 36 questions, do not trust differences of one or two questions; 06.07 discusses how many questions an evaluation needs.

The printed note sums it up: results depend on this corpus and this embedder, so measure on
your own documents before choosing.

### Why it is designed this way

- **Why words, not tokens?** Words need no tokenizer and keep the code readable. Production splitters count tokens of the embedding model, because the 256-token limit is in tokens. The conversion here (≈ 1.33 tokens per word) is approximate and varies with codes, numbers, and punctuation.
- **Why greedy packing?** It is linear time and keeps units in order. An optimal packing (balanced chunk sizes) is possible but rarely changes retrieval.
- **Why a breadcrumb instead of metadata alone?** Metadata such as `section` is available for filtering and citing, but the embedder only sees the text. Putting "Warranty Policy > Coverage periods by product" into the text lets a bare table row match a warranty question.
- **Why the recursive order blank line → line → ". " → space?** It goes from the strongest boundary the text has to the weakest, and only uses a weaker one where a piece is still too long.

### Variants and related ideas

- **Token-based sizes**, measured with the embedding model's tokenizer.
- **Semantic chunking:** embed each sentence and start a new chunk where the similarity between neighbours drops. More expensive to build, sometimes better on unstructured prose.
- **Parent-child (small-to-big) retrieval:** embed small chunks for precise matching, but hand the LLM the larger parent section they came from. This separates the two forces: small for the vector, big for the prompt.
- **Contextual chunk headers:** a sentence or two describing where the chunk sits in its document, written by an LLM at indexing time; the breadcrumb is the free version of this idea.
- **Structure-aware loaders** (06.03) give chunkers real headings, pages, and table cells to respect.

### Failure modes and limits

- **Tables cut in half**: a row without its header row loses its meaning. Heading-aware packing keeps a table with its section; fixed windows do not.
- **Tiny chunks** from short paragraphs or the last window of a document ("card.", or the 7-word date chunk) add noise to every search.
- **Truncation past ~190 words** with this embedder: the end of a large chunk is invisible to retrieval.
- **Documents without structure** (transcripts, scanned text) give heading-aware chunking nothing to work with; it falls back to one section per document.
- **Re-chunking is a full re-index.** Changing the chunker means re-embedding every chunk, so choose with measurements before the corpus is large.

### Check your understanding

1. A 500-word document is chunked with s = 120 and o = 30. How many chunks, and how many stored words?

<details><summary>Answer</summary>

Stride 90. ⌈(500 − 30) / 90⌉ = ⌈5.22⌉ = 6 chunks. Windows start at 0, 90, 180, 270, 360, 450; the first five have 120 words and the last has 50. Stored words = 5 × 120 + 50 = 650, 30% more than 500.

</details>

2. Why did document recall@5 stay between 0.86 and 0.92 while evidence@5 ranged from 0.58 to 0.83?

<details><summary>Answer</summary>

Document recall only asks whether any top-5 chunk comes from a source document, which almost every chunker achieves. Evidence@5 asks whether the answer sentence is intact in one of those chunks, which depends directly on where the boundaries fall.

</details>

3. Pack these sentences with max 10 words: 4, 5, 3, 8, 2 words. What chunks result?

<details><summary>Answer</summary>

4 + 5 = 9; adding 3 makes 12 > 10, close [4, 5]. 3; adding 8 makes 11, close [3]. 8 + 2 = 10, which is not more than 10, so [8, 2]. Three chunks: 9, 3, and 10 words.

</details>

4. fixed+overlap at 250 words had the best evidence@5. Give two reasons not to adopt it without further measurement.

<details><summary>Answer</summary>

Its five chunks hold more than three times the words of the heading-aware chunks, so it uses more of the LLM's context and costs more per question, and part of each chunk (past about 190 words) was never seen by the embedder. Also, its lead over headings/120 is one question out of 36, which is within noise.

</details>

5. Why does the heading-aware chunker add the breadcrumb to the chunk text instead of only storing it as metadata?

<details><summary>Answer</summary>

The embedding model only sees the text. A table row such as "Ridgeline 2P Tent | HP-TENT-2P | Lifetime" contains no word about warranties; with "Warranty Policy > Coverage periods by product:" in front, its vector moves toward warranty questions.

</details>

## Code Walkthrough

- **Constants:** `SIZES = (60, 120, 250)`, `OVERLAP_FRACTION = 0.2`, `TOP_K = 5`, `EVIDENCE_WORDS = 8`. `CONFIGS` runs four strategies at three sizes and `recursive` at 120 only, to keep the run under two minutes on a CPU.
- **`word_windows()`, `split_sentences()`, `pack()`:** the three building blocks. `pack()` never cuts a unit unless it alone exceeds the limit.
- **`fixed_size()`, `fixed_overlap()`, `sentence_packed()`:** one line each on top of the building blocks.
- **`heading_sections()` and `heading_aware()`:** a stack of `(level, heading)` pairs tracks the heading path; a new `##` pops any `##` or `###` below it. The level-1 heading is the title and starts every breadcrumb.
- **`recursive_split()`:** the recursion over `RECURSIVE_SEPARATORS`, then `pack()` with the separator that was removed as the joiner.
- **`VectorCache`:** embeds each configuration's chunks once per run and keeps the normalized matrix in memory, so step 5 reuses step 3's vectors.
- **`evaluate()`:** one matrix product `queries @ matrix.T` for all 36 questions, `argsort` per row, then document recall and MRR via `common.retrieval`, and the evidence check on normalized text.
- **`best_of()`:** sorts by (evidence@5, MRR, fewer chunks).

## Run It

```bash
uv run python modules/06-rag/02-chunking-strategies/main.py
```

Output (captured in CI with all-MiniLM-L6-v2 on a 4-core CPU; no chat model is used in this
lesson, so the CI model setting, Ollama qwen2.5:1.5b instead of the course default
qwen2.5:3b, does not affect it; trimmed, `...` marks dropped lines):

```text
[Step 1] Load documents and the answerable golden questions
------------------------------------------------------------------------
  documents                    30
  total words                  20,217
  answerable questions         36
  example evidence key         q01: 'unused items in their original condition can be'

[Step 2] Same document, five chunkers: first chunk of warranty-policy.md at 60 words
------------------------------------------------------------------------

  fixed (17 chunks, first chunk 60 words)
    starts: # Warranty Policy Last updated: February 10, 2026 Harbor & Pine Outfit...
    ends:   ...om a return: a return is about whether you want to keep an item, and a
  ...
  sentences (19 chunks, first chunk 40 words)
    starts: # Warranty Policy Last updated: February 10, 2026 Harbor & Pine Outfit...
    ends:   ...rs, how long coverage lasts for each product, and how to file a claim.

  headings (23 chunks, first chunk 7 words)
    starts: Warranty Policy: Last updated: February 10, 2026...
    ends:   ...Warranty Policy: Last updated: February 10, 2026

  recursive (21 chunks, first chunk 40 words)
  ...

[Step 3] Embed and evaluate 13 configurations
------------------------------------------------------------------------
  fixed/60                     354 chunks embedded in 4.6 s
  ...
  headings/250                 321 chunks embedded in 5.4 s
  recursive/120                215 chunks embedded in 4.9 s

[Step 4] Results (answerable questions; evidence@5 = golden quote inside a top-5 chunk)
------------------------------------------------------------------------
  strategy       size  chunks  mean words  max  recall@1  recall@5  MRR   evidence@5
  -------------  ----  ------  ----------  ---  --------  --------  ----  ----------
  fixed          60    354     57          60   0.67      0.86      0.76  0.64
  fixed          120   185     109         120  0.67      0.89      0.74  0.64
  fixed          250   96      211         250  0.72      0.86      0.79  0.75
  fixed+overlap  60    428     58          60   0.69      0.86      0.78  0.58
  fixed+overlap  120   216     114         120  0.61      0.89      0.71  0.75
  fixed+overlap  250   108     223         250  0.72      0.89      0.79  0.83
  sentences      60    394     51          60   0.67      0.86      0.78  0.64
  sentences      120   189     107         120  0.64      0.89      0.75  0.72
  sentences      250   96      211         250  0.67      0.86      0.77  0.75
  headings       60    497     46          74   0.61      0.92      0.75  0.69
  headings       120   335     64          128  0.58      0.92      0.73  0.81
  headings       250   321     67          235  0.58      0.92      0.72  0.81
  recursive      120   215     94          120  0.69      0.86      0.78  0.72
  best configuration           fixed+overlap at 250 words
  its evidence@5 / MRR         0.83 / 0.79
  Notes: the embedding model reads at most ~256 tokens (~190 words), so the end of a
  250-word chunk is invisible to it. Smaller chunks rank documents well but often
  cut the evidence in half. Results depend on this corpus and this embedder: measure
  on your own documents before choosing.

[Step 5] One table question, fixed/60 vs fixed+overlap/250 (cached vectors)
------------------------------------------------------------------------
  question                     How long is the Cascade filter guaranteed, and does that include the cartridge inside?
  evidence key                 cascade water filter hp-filt-cas 2 years housing only;

  fixed/60: top-1 chunk from care-guide-water-filter.md, evidence inside: False
    # Care Guide: Cascade Water Filter Last updated: April 20, 2026 Product: Cascade Water Filter (SKU HP-FILT-CAS) Good care keeps a water filter flowing fast and working safely for many seasons. Most filter problems we see...

  fixed+overlap/250: top-1 chunk from care-guide-water-filter.md, evidence inside: False
  ...
```

The heading-aware rows have a `max` above the size limit (74 at 60, 128 at 120) because the
breadcrumb does not count toward the limit.

## Experiment

1. Add `("headings", 40)` and `("fixed+overlap", 180)` to `CONFIGS`. Does a size near the embedder's ~190-word limit keep overlap's evidence lead?
2. Compare at equal context: give the 60-word configurations `TOP_K = 20` and the 250-word ones `TOP_K = 5` (about 1,200 words each). Which strategy wins evidence now?
3. Change `OVERLAP_FRACTION` to 0.5. How many more chunks, and does evidence@5 at 60 words get better or worse?
4. Remove the breadcrumb in `heading_aware()` (return just `body`). How much do recall@5 and evidence@5 drop?
5. Change `EVIDENCE_WORDS` to 4 and to 12. Which rankings of strategies stay the same?

## Exercises

Open `exercises.py`.

1. **Easy:** `split_sentences(text)`: the regex sentence splitter, line by line, keeping "$0.70" and "e.g. a towel" whole.
2. **Medium:** `pack(units, max_words)`: greedy packing that never splits a unit unless it alone is too long.
3. **Hard:** `heading_aware_chunks(markdown_text, doc_title, max_words)`: sections from a heading stack, paragraphs packed per section, and a `Title > Section` breadcrumb on every chunk.

```bash
uv run pytest modules/06-rag/02-chunking-strategies --target=exercises
```

## Common Pitfalls

- **Measuring only document-level recall.** It hides the effect of chunking almost entirely (0.86 to 0.92 here). Measure whether the evidence survives.
- **Chunks longer than the embedder's limit.** The tail is silently ignored by retrieval. Check `max_seq_length` and count tokens, not characters.
- **Comparing chunk sizes at the same k.** Five big chunks carry far more text than five small ones. Compare at equal context budget too.
- **Splitting tables away from their headers.** A row of numbers without column names or a section title is nearly unretrievable.
- **Reading one-question differences as wins.** On 36 questions, 0.03 is one question.
- **Changing the chunker without re-embedding.** Stored vectors belong to the exact chunker, size, and model that produced them.

## Industry Reality Check

- **Established:** chunks of a few hundred tokens with some overlap as a default; splitting on document structure (headings, paragraphs) when it exists; attaching document and section metadata to every chunk.
- **Emerging:** parent-child retrieval, LLM-written contextual headers per chunk, and semantic chunking on similarity drops.
- **Likely hype:** "the optimal chunk size is N tokens". The best configuration depends on the documents, the questions, and the embedder; this lesson's best and second-best differ by one question.

## Key Takeaways

- Small chunks lack context; large chunks dilute their vector and, past about 190 words with this embedder, are truncated.
- Overlap o multiplies chunk count by about s / (s − o): 25% more for o = 20% (1.13 to 1.21 measured).
- Document recall barely separates chunkers (0.86 to 0.92); evidence@5 does (0.58 to 0.83).
- fixed+overlap/250 scored best (0.83), and headings/120 came within one question (0.81) with about a third of the context.
- Measure chunkers on your own documents and questions, at equal context budget, before choosing.

## Go Deeper

- 🛠 **Sentence Transformers documentation**, UKP Lab / Hugging Face (Beginner). Explains `max_seq_length`, pooling, and truncation for the embedding model this lesson uses. [sbert.net](https://www.sbert.net/)
- 📄 **Introducing Contextual Retrieval**, Anthropic (Intermediate). Shows how prefixing each chunk with generated context reduces retrieval failures, a stronger version of the breadcrumb. [anthropic.com](https://www.anthropic.com/news/contextual-retrieval)
- 📄 **Lost in the Middle: How Language Models Use Long Contexts**, Liu et al., 2023 (Intermediate). Why handing the model more and longer chunks does not automatically help. [arxiv.org](https://arxiv.org/abs/2307.03172)

## Next

[06.03 — Loading PDF, HTML, and Markdown](../03-document-loading/README.md)
