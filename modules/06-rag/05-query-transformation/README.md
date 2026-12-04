# 06.05 — Query Rewriting, Multi-Query, and HyDE
> Prerequisites: [06.04](../04-reranking/README.md) | Time: 1.5 h | Requires: local (Ollama)
> Library versions: ollama 0.6.4, sentence-transformers 6.3.0, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Explain the vocabulary mismatch between how customers ask and how documents are written, and show it on a real question.
2. Implement three query transformations (rewriting, multi-query with reciprocal rank fusion, and HyDE) and compute an RRF fusion of three rankings by hand.
3. Explain why a made-up answer can be a better search key than the question itself, and why its facts must never reach the user.
4. Measure the extra LLM calls and latency each method adds, and decide from your own numbers whether a method is worth it.
5. Recognize the failure modes: query drift, hallucinated rewrites, and badly formatted lists from a small model.

## Connecting to What You Know

Every search box you have built has some query preprocessing: lowercasing, spelling correction,
synonym expansion, "did you mean...". It sits in front of the index the way middleware sits in
front of a handler: the handler (the index) stays the same, and the request is reshaped before it
arrives. **Query transformation** is that middleware, written by an LLM. It runs on every search,
so it costs latency on every request, exactly like a synchronous middleware that calls another
service.

Two more anchors. **Multi-query** is a fan-out: send several variants of one request, then merge
the responses. You merged ranked lists from two retrievers with reciprocal rank fusion in 05.05;
here the lists come from several phrasings of the same question. **HyDE** is query by example: instead
of describing what you want, you hand the index a sample of what a matching record looks like.

## The Big Idea (Plain English)

Imagine a library whose catalogue is written by lawyers, and a visitor who asks the front desk,
"when do I get my money back?". A literal-minded clerk searches the catalogue for "money back" and
finds little, because the catalogue says "refund issued to the original payment method". A good
librarian does three things. First, they translate: "you mean the refund timeline". Second, when
unsure, they look under several headings ("refunds", "returns", "payment") and bring the books
that show up under most of them. Third, the cleverest trick: they imagine what the answer page
would probably say, "Refunds are issued within 5 business days to the original payment method",
and look for a page that reads like that.

Those are the three methods in this lesson. **Rewriting** is the translation. **Multi-query** is
looking under several headings and trusting agreement. **HyDE** (Hypothetical Document
Embeddings) is imagining the answer page and searching for pages that look like it. The imagined
page may get the details wrong (maybe the real refund takes 7 days), but it is written in the
catalogue's language, so it lands near the right shelf. The librarian then reads the *real* page to
the visitor, never the imagined one.

Where the analogy breaks down: a librarian understands the visitor's intent. The LLM only predicts
plausible text. It can "translate" a question into a different question, and it can invent a
confident answer page about a policy that does not exist. A human librarian also costs nothing
extra per question, while every LLM call here adds roughly 1 to 2 seconds on a laptop CPU.

## Where You've Seen This

- **Web search engines** rewrite queries all the time: spelling fixes, synonyms, and expanding "nyc weather" into a structured intent.
- **Chat assistants with retrieval** turn a follow-up such as "what about for Pro members?" into a standalone search query that includes the earlier topic before they search.
- **Customer support search** is the classic vocabulary-mismatch case: customers write "money back on my card", policies write "refund to the original payment method".
- **RAG frameworks** ship multi-query retrievers and HyDE-style retrievers as ready-made components, which is a sign of how often teams reach for them.

## How It Actually Works

### The problem: questions and documents speak different languages

Take question q03 from the golden set: "My return got to your warehouse. When will the money be
back on my card?". The returns policy answers it with sentences like "the refund is issued to the
original payment method". The question and the answer share almost no content words: "money",
"back", "card" against "refund", "issued", "payment method". This is the **vocabulary mismatch**
problem: the same meaning expressed in different words by different people.

Embeddings (05.01) reduce the problem but do not remove it. An embedding model places texts close
together when they were seen in similar contexts during training. A customer's question and a
policy paragraph differ in more than vocabulary. They differ in form (a question against a
statement), in person ("my card" against "the customer's"), and in register (casual against formal).
All of that ends up in the vector. In the run, the plain question put a right passage at rank 2 for
q03, not rank 1. On the 20 questions in this lesson, the original question found a right passage at
rank 1 for 13 of them (65%).

### Intuition, built step by step

**Step 1: what the embedding of a question contains.** The vector for "When will the money be back
on my card?" encodes the topic (refunds), but also "this is a question", "this is about timing",
and "this is first person and casual". Cosine similarity compares all of it. A passage that matches
the topic but not the form scores lower than it should.

**Step 2: what a careful user does.** Experienced users of an internal search tool learn to type
"refund processing time" instead of their real question. They are translating into document
language by hand.

**Step 3: let the LLM do the translation.** That is **query rewriting**: one LLM call turns the
question into a short search query in policy terms, and the search uses only the rewrite. In the run,
q03 became "refund processing time for returned items to my bank account", and the right passage
moved from rank 2 to rank 1.

**Step 4: do not bet on one translation.** A single rewrite can be wrong. **Multi-query retrieval**
asks the LLM for several alternative phrasings, searches with each one *and* with the original,
and fuses the rankings. A passage that ranks well for most phrasings is likely relevant. A passage
that only one odd phrasing found gets little weight.

**Step 5: search answer-to-answer instead of question-to-answer.** The documents contain answers,
not questions. So ask the LLM to write a short *hypothetical* answer passage in the style of the
documents, embed that, and search with it. That is **HyDE**. The fake passage has the same form,
person, and register as the real one, so its vector lands closer to it.

### Precise definitions

Let q be the user's question, LLM(·) one chat call at temperature 0, embed(·) the embedding model,
and search(x, k) the top-k passage ids ranked by cosine similarity between embed(x) and each
passage vector.

- **Original:** ranking = search(q, 20).
- **Rewrite:** q′ = LLM(rewrite prompt with q). ranking = search(q′, 20). One LLM call, one search. The original question is discarded.
- **Multi-query:** p₁, …, pₙ = LLM(multi prompt with q), parsed into lines, with n = 3. The query set is Q = {q, p₁, …, pₙ} minus duplicates. Run search(x, 20) for every x in Q, then fuse with reciprocal rank fusion:

  RRF(d) = Σ over rankings r that contain d of 1 / (k + rankᵣ(d))

  - **d** is a passage id.
  - **rankᵣ(d)** is its position in ranking r, starting at 1. A ranking that does not contain d adds nothing.
  - **k = 60**, the constant from the original RRF paper. It keeps the gap between rank 1 (1/61 = 0.01639) and rank 2 (1/62 = 0.01613) small, so appearing in many lists matters more than being first in one.

  One LLM call, n + 1 searches.
- **HyDE:** h = LLM(HyDE prompt with q), a 2 to 3 sentence passage written "as the policy itself". ranking = search(h, 20). One LLM call, one search. The vector of h replaces the vector of q.

Every method is evaluated the same way as in 05.05: a hit is a passage from one of the question's
source documents, recall@k is the share of questions with a hit in the top k, and MRR@10 averages
1 / (rank of the first hit), counting 0 when there is none in the top 10.

```mermaid
flowchart LR
    Q[question] --> O["original: embed question"]
    Q --> RW["rewrite: 1 LLM call"] --> R1["embed rewrite"]
    Q --> MQ["multi-query: 1 LLM call<br/>3 phrasings"] --> MS["embed question + each phrasing<br/>4 searches"] --> F["RRF, k = 60"]
    Q --> HY["HyDE: 1 LLM call<br/>fake policy passage"] --> H1["embed fake passage"]
    O --> IDX[("same index<br/>332 passages")]
    R1 --> IDX
    F --> IDX
    H1 --> IDX
```

*What to notice:* the index never changes. All three methods only change what you search with, and
each one pays for one LLM call before the first search can start.

### Worked example by hand: fusing three rankings

Multi-query with the original question and two phrasings gives three rankings (top 4 shown):

| query | rank 1 | rank 2 | rank 3 | rank 4 |
|---|---|---|---|---|
| original | A | B | C | D |
| phrasing 1 | B | A | E | C |
| phrasing 2 | B | C | A | F |

The contributions with k = 60 are 1/61 = 0.016393, 1/62 = 0.016129, 1/63 = 0.015873, and
1/64 = 0.015625.

| passage | ranks | sum | RRF |
|---|---|---|---|
| B | 2, 1, 1 | 0.016129 + 0.016393 + 0.016393 | 0.048915 |
| A | 1, 2, 3 | 0.016393 + 0.016129 + 0.015873 | 0.048395 |
| C | 3, 4, 2 | 0.015873 + 0.015625 + 0.016129 | 0.047627 |
| E | -, 3, - | 0.015873 | 0.015873 |
| D | 4, -, - | 0.015625 | 0.015625 |
| F | -, -, 4 | 0.015625 | 0.015625 |

Fused order: B, A, C, E, D, F (D and F tie, and the tie is broken by id). Three things to see.
B beats A although the original question put A first, because two of three phrasings preferred B.
Every passage found by all three queries (B, A, C) scores about three times as much as any passage
found by one (E, D, F). And this is also the risk: if both phrasings had drifted to a different
topic, their two votes would outvote the original question.

### Worked example by hand: why a fake answer embeds closer

A toy model with 3 dimensions makes the HyDE argument concrete. Pretend the dimensions mean
"question form", "refund topic", and "formal policy wording". Real models have 384 dimensions
that do not have such clean meanings, so treat this as an illustration, not as data.

| text | vector | length |
|---|---|---|
| question q: "When will the money be back on my card?" | (0.9, 0.4, 0.1) | 0.990 |
| real passage p: "The refund is issued to the original payment method..." | (0.1, 0.5, 0.85) | 0.991 |
| HyDE passage h: "Refunds are processed within 7-10 business days..." | (0.15, 0.45, 0.8) | 0.930 |

Cosine similarity is the dot product divided by the product of the lengths:

- cos(q, p) = (0.9 × 0.1 + 0.4 × 0.5 + 0.1 × 0.85) / (0.990 × 0.991) = 0.375 / 0.981 = 0.382
- cos(h, p) = (0.15 × 0.1 + 0.45 × 0.5 + 0.8 × 0.85) / (0.930 × 0.991) = 0.920 / 0.922 = 0.998

Both q and p are about refunds (similar second coordinate), but q is a question and p is a policy
statement, and that difference dominates. The fake passage h is wrong about the details (the
real policy may not say 7-10 days), yet it is shaped like p, so it sits almost on top of it.
Wrong details shift the vector only a little, because most of the vector encodes topic and style,
not the exact number.

This is also why HyDE matters most for **symmetric** embedding models such as all-MiniLM-L6-v2,
the model used here. A symmetric model embeds every text the same way, whether it is a query or a
passage. **Asymmetric** models are trained on (query, passage) pairs and expect a marker such as
"query: " or "passage: " in front of the text, so they learn to map a question near its answer.
With an asymmetric model, the gap HyDE closes is already smaller, and HyDE often helps less.

### What the run measured

Step 3 of the run, on 20 answerable questions (6 lookup, 5 table, 6 multi_doc, 3 conflict):

| method | recall@1 | recall@5 | MRR@10 | LLM calls/q | extra ms/q |
|---|---|---|---|---|---|
| original | 65% | 90% | 0.755 | 0 | - |
| rewrite | 75% | 90% | 0.812 | 1 | +773 |
| multi-query (RRF) | 65% | 90% | 0.746 | 1 | +2147 |
| HyDE | 70% | 100% | 0.829 | 1 | +2166 |

Read it in questions, not percentages, because one question is 5 points here:

- **Rewrite** put a right passage first for 15 of 20 questions instead of 13. Recall@5 did not move (18 of 20).
- **HyDE** had the best MRR (0.829) and found a right passage in the top 5 for all 20 questions, against 18 for the original. Recall@1 rose by one question (14 against 13).
- **Multi-query did not help.** Its MRR (0.746) was slightly *below* the original (0.755). The examples in step 5 show why. For q05 the 1.5-billion-parameter model wrote phrasings such as "Line 1: Could you please inform me of the specific type of ...": the parser does not strip a "Line 1:" label, and the phrasings asked different questions from the customer's. Three drifted phrasings get three votes against the original's one. For q03, the phrasings looked reasonable, but the fused rank (4) was still worse than the original's (2).
- **Conflict questions** scored MRR 1.00 for every method, so there was nothing to gain there. The largest gains were on lookup questions (MRR 0.56 for the original, 0.64 for rewrite, 0.67 for HyDE).

A difference of one or two questions out of 20 is within noise. 06.07 shows how to put a number
on that. The honest summary of this run: rewriting and HyDE gave small gains, multi-query gave
none, and all three cost about 0.8 to 2.2 seconds per search with this model.

### Where the time goes

The run made 60 LLM calls (20 questions × 3 methods) and spent 100.9 s in them, about 1.7 s per
call on average. Rewrite is the cheapest (+773 ms) because its reply is capped at 40 tokens and is
usually much shorter. Multi-query (+2147 ms) and HyDE (+2166 ms) write 100 or more tokens. The
extra searches in multi-query are cheap next to the LLM call: one embedding plus a matrix product
over 332 passages takes milliseconds. The cost of an LLM call grows with the number of tokens it
*writes*, so the length of the transformed query is the main latency control.

```mermaid
sequenceDiagram
    participant U as user
    participant A as app
    participant L as LLM
    participant I as index
    U->>A: question
    A->>L: "write a policy passage that answers this"
    Note over L: about 2 s on a 4-core CPU
    L-->>A: hypothetical passage
    A->>I: search with embed(passage)
    I-->>A: top 20 real passages
    A->>L: answer from the real passages (06.01)
    L-->>U: answer
```

*What to notice:* HyDE adds a full LLM round trip before retrieval starts, and the user waits for
it on every question, before the answering call even begins.

### Why it is designed this way

- **Why keep the original question in the multi-query pool?** A rewrite can lose information. With the original in the pool, the fused ranking still has one vote from the user's own words. Without it, three bad phrasings decide everything.
- **Why RRF and not averaging cosine scores?** Cosine values from different queries are on slightly different scales: a long HyDE-like query has a different score distribution from a short one. Ranks are always comparable. This is the same argument as in 05.05.
- **Why temperature 0?** The same question should get the same rewrite every time, so results are repeatable and debuggable. A random rewrite turns retrieval into a lottery.
- **Why cap max_tokens?** Every output token is latency the user waits for. A rewrite needs a few words, not a paragraph.
- **Why is the HyDE passage never shown?** It is a search key generated without any evidence. In step 5, the HyDE passage for q05 said "we do not currently provide the service of replacing worn-out soles". That happens to match the real policy, but the model guessed it. On another question the guess will be wrong.

### Variants and related ideas

- **Conversational query condensation:** rewrite a follow-up ("and for Pro members?") into a standalone query using the chat history. This is the most common rewrite in production chat assistants, because a follow-up on its own often retrieves nothing useful.
- **Query decomposition:** split a multi-part question ("Is the pole covered, and how do I send it in?") into sub-questions, retrieve for each, and merge. Useful for multi_doc questions.
- **Step-back prompting:** ask a more general question first ("What is the warranty policy for tents?") and retrieve for both.
- **HyDE with averaging:** the HyDE paper generates several hypothetical documents and averages their embeddings together with the question's, which smooths out a single bad guess.
- **Pseudo-relevance feedback:** a classic search technique with no LLM. Take words from the top results of a first search and add them to the query.
- **Query routing:** decide per query whether to transform at all, for example skip transformation when the query contains a product code and send it to keyword search (05.05).

### Failure modes and limits

- **Query drift.** The rewrite answers a different question. q03's rewrite changed "my card" into "my bank account". Here it still retrieved the right passage, but a rewrite that changes the product, the date, or the customer type will retrieve the wrong policy. q05's rewrite ("Repair soles for worn-out trail runners") moved the right passage from rank 1 to rank 3.
- **Hallucinated specifics.** A rewrite or HyDE passage can add facts that are not in the question, such as a product name or a time frame. Those words pull the search toward documents that mention them.
- **Format failures.** Small models ignore "exactly 3 lines" and add headers, numbering, or labels such as "Line 1:". Parse the reply like any untrusted upstream payload: strip bullets, drop headers, deduplicate, cap the count, and fall back to the original question.
- **Exact terms get lost.** A rewrite may paraphrase away an SKU or error code that keyword search needed. Keep the original question in the pool, or route such queries elsewhere.
- **Latency and cost on every request.** 0.8 to 2.2 s per search here. With a cloud model, every search also costs tokens.
- **When not to use it:** when the users' wording already matches the documents (internal tools used by the authors of the documents), when queries are mostly exact codes, when latency matters more than a few points of recall, or when a re-ranker (06.04) already fixes the ordering.

### Check your understanding

1. Three rankings: original [X, Y, Z], phrasing 1 [Y, Z, X], phrasing 2 [W, Y, X]. Compute the RRF score of Y and of X with k = 60. Which ranks first?

<details><summary>Answer</summary>

Y has ranks 2, 1, 2: 1/62 + 1/61 + 1/62 = 0.016129 + 0.016393 + 0.016129 = 0.048651. X has ranks 1, 3, 3: 1/61 + 1/63 + 1/63 = 0.016393 + 0.015873 + 0.015873 = 0.048139. Y ranks first, although the original question put X first.

</details>

2. Why can a HyDE passage with a wrong number still retrieve the right passage?

<details><summary>Answer</summary>

Most of an embedding encodes topic, vocabulary, and style. A fake policy passage about refund timing shares all of those with the real one, so its vector lands close to it. One wrong number changes the vector only a little. The real passage is then what the answer is built from.

</details>

3. In the run, multi-query had a lower MRR than the plain question. Name two causes visible in the output.

<details><summary>Answer</summary>

The small model wrote phrasings that drifted from the customer's question (q05's phrasings asked about "the specific type of" product and about having trail runners), and it decorated them with "Line 1:" labels that the parser does not remove. With RRF, three drifted phrasings outvote the original question.

</details>

4. Rewrite added about 0.8 s per query and HyDE about 2.2 s, with the same number of LLM calls. Why the difference?

<details><summary>Answer</summary>

LLM latency is dominated by the number of tokens it writes. The rewrite prompt asks for only a query and caps the reply at 40 tokens. The HyDE prompt asks for a 2 to 3 sentence passage, capped at 110 tokens.

</details>

5. Your users search an internal wiki with error codes like `E-4012`. Would you add query rewriting? What would you do instead or in addition?

<details><summary>Answer</summary>

Probably not as the only path: a rewrite may paraphrase the code away, and exact codes are what keyword search handles well. Route queries that contain a code pattern to keyword or hybrid search (05.05), or keep the original query in a multi-query pool so the code still gets a vote.

</details>

## Code Walkthrough

- **Prompts and `MAX_TOKENS`:** three short prompts, each asking for "only" the query, the lines, or the passage. Every call caps output tokens (40, 100, 110), because this cost is paid on every search.
- **`parse_lines()`:** treats the LLM reply as untrusted input. It strips bullets and numbers (`_BULLET`), quote marks, and header lines ending in ":", drops duplicates ignoring case, and stops at `max_items`. It does not strip labels such as "Line 1:", which is why they appear in step 5.
- **`clean_query()`:** the first usable line of the rewrite without a "Search query:" label, falling back to the original question if the reply is empty.
- **`rrf()`:** sums 1 / (k + rank) per id, counting a duplicate inside one ranking only once at its best position, and sorts by score with ties broken by id.
- **`Transformer`:** one method per technique. `ask()` calls the LLM at temperature 0 and records calls and milliseconds per method. `multi_query()` always keeps the original question in the pool. `hyde()` collapses whitespace in the passage and searches with it.
- **`select_questions()`:** a deterministic round-robin over question types, so 20 questions include every answerable type.
- **`first_relevant_rank()` and `metrics()`:** document-level hits, recall@1, recall@5, and MRR@10.
- **Step 5's `change()`:** picks the two questions whose reciprocal rank changed most for any method, in either direction, so you see both a win and a loss.

## Run It

```bash
uv run python modules/06-rag/05-query-transformation/main.py
```

Output captured in CI with Ollama `qwen2.5:1.5b` (the course default is `qwen2.5:3b`) and
`all-MiniLM-L6-v2` on a 4-core CPU. The whole script took 112 s. Trimmed; dropped lines are
marked `...`:

```text
[Step 1] Index the passages and pick the questions
------------------------------------------------------------------------
  passages                     332
  embedder                     sentence-transformers/all-MiniLM-L6-v2
  chat model                   ollama / qwen2.5:1.5b
  questions                    20  {'lookup': 6, 'table': 5, 'multi_doc': 6, 'conflict': 3}
  LLM call budget              20 x 3 = 60

[Step 2] Run all four methods on every question
------------------------------------------------------------------------
  [ 1/20] q01 done
  [ 2/20] q02 done
  ...
  [20/20] q36 done
  wall time                    102.6 s

[Step 3] Retrieval quality and cost per method
------------------------------------------------------------------------
  method             recall@1  recall@5  MRR@10  LLM calls/q  extra ms/q
  -----------------  --------  --------  ------  -----------  ----------
  original           65%       90%       0.755   0            -
  rewrite            75%       90%       0.812   1            +773
  multi-query (RRF)  65%       90%       0.746   1            +2147
  HyDE               70%       100%      0.829   1            +2166
  LLM calls in total           60
  LLM time in total            100.9 s
  Extra latency is mostly the LLM call; multi-query also runs 4 searches, not 1.

[Step 4] Per question type (MRR)
------------------------------------------------------------------------
  type       n  original  rewrite  multi-query (RRF)  HyDE
  ---------  -  --------  -------  -----------------  ----
  lookup     6  0.56      0.64     0.52               0.67
  table      5  0.80      0.83     0.80               0.87
  multi_doc  6  0.79      0.88     0.81               0.88
  conflict   3  1.00      1.00     1.00               1.00

[Step 5] Two examples: what the LLM actually searched with
------------------------------------------------------------------------

  q05 (lookup): The tread on my trail runners is gone. Can your repair shop put new soles on them?
    rewrite:   Repair soles for worn-out trail runners
    phrasings:
      - Line 1: Could you please inform me of the specific type of ...
      - Line 2: Are you seeking assistance with replacing the worn-...
      - Line 3: Could you let me know if you have trail runners wit...
    HyDE:      Our repair shop offers a variety of services to maintain and enhance the performance of your footwear. Unfortunately, we do not currently provide the service of replacing worn-out soles on trail ru...
    first right passage: original 1, rewrite 3, multi-query (RRF) 1, HyDE 2

  q03 (lookup): My return got to your warehouse. When will the money be back on my card?
    rewrite:   refund processing time for returned items to my bank account
    phrasings:
      - When will the refund be credited to your account?
      - How soon will the funds be available on your card?
      - When will the balance be restored on your payment method?
    HyDE:      Please note that refunds will typically be processed within 7-10 business days after the return is received and inspected. The funds will be credited to your original payment method as soon as the ...
    first right passage: original 2, rewrite 1, multi-query (RRF) 4, HyDE 1

  The HyDE passage may state wrong facts; that is fine for search, never for answers.
```

How to read it: q05 is a case where every transformation made things the same or worse (the
original question already had the answer at rank 1). q03 is the vocabulary-mismatch case where
rewrite and HyDE helped, while multi-query got worse despite sensible phrasings. With the default
3b model, expect different phrasings and probably cleaner lists. Rerun and compare.

## Experiment

1. Switch to the course default model (`GENAI_OLLAMA_MODEL=qwen2.5:3b` in `.env`) and rerun. Does multi-query still lose to the original? Do the "Line 1:" labels disappear?
2. In `Transformer.multi_query()`, remove the original question from `queries`. How much does multi-query's MRR change, and on which questions?
3. Change `hyde()` to search with the question and the HyDE passage joined into one string. Is that better or worse than either alone?
4. Set `N_PHRASINGS` to 1 and to 5. Plot extra milliseconds against MRR.
5. Raise `limit` in `main()` from 20 to 36 (all answerable questions). Do the differences between methods shrink, grow, or change sign?

## Exercises

Open `exercises.py`.

1. **Easy:** `parse_lines(reply, max_items)`: clean a "one item per line" reply into distinct items, removing bullets, numbers, quotes, and header lines.
2. **Medium:** `rrf(rankings, k)`: reciprocal rank fusion with duplicates counted once per ranking and ties broken by id.
3. **Hard:** `multi_query_search(question, generate, search, k)`: the whole multi-query step with the original question always searched and duplicate phrasings dropped.

```bash
uv run pytest modules/06-rag/05-query-transformation --target=exercises
```

## Common Pitfalls

- **Replacing the question instead of adding to it.** A single rewrite that drifts loses the user's own words. Keep the original in the pool, or compare against it.
- **Showing the HyDE passage or the rewrite to the user.** They are search keys generated without evidence. Only retrieved text may support the answer.
- **Trusting list formatting.** Small models add numbering, labels, and headers. Parse defensively and fall back to the original question.
- **Ignoring latency.** One LLM call before every search can double the time to first token. Measure it, as step 3 does.
- **Declaring a winner from 20 questions.** One question is 5 points here. Rerun on more questions before changing production.
- **Non-zero temperature.** A different rewrite on each run makes retrieval results unrepeatable.

## Industry Reality Check

- **Established:** condensing a conversational follow-up into a standalone query; multi-query and HyDE retrievers as standard building blocks in RAG frameworks; measuring retrieval before and after any query change.
- **Emerging:** routing that decides per query whether to transform, decompose, or send the query to keyword search; small, fast models dedicated to query rewriting.
- **Likely hype:** "query transformation always improves RAG". In this run, multi-query lowered MRR slightly, and the gains from rewrite and HyDE were one or two questions out of 20, at 0.8 to 2.2 s extra per search.

## Key Takeaways

- Questions and documents differ in words, form, and register; that vocabulary mismatch costs retrieval quality even with embeddings.
- Rewrite translates the question, multi-query hedges with several phrasings fused by RRF, and HyDE searches with a fake answer that looks like the real one.
- Each method adds one LLM call before retrieval: +773 ms (rewrite) to +2166 ms (HyDE) per query here.
- In this run HyDE had the best MRR (0.829 vs 0.755), rewrite the best recall@1 (75% vs 65%), and multi-query did not help (0.746).
- Generated queries and passages are search keys only; never show them as facts.

## Go Deeper

- 📄 **Precise Zero-Shot Dense Retrieval without Relevance Labels**, Gao, Ma, Lin, and Callan (Intermediate). The original HyDE paper, including the averaging of several hypothetical documents with the query. [arxiv.org](https://arxiv.org/abs/2212.10496)
- 📄 **Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods**, Cormack, Clarke, and Büttcher (Intermediate). The short paper behind the RRF formula and the k = 60 constant used for multi-query fusion. [plg.uwaterloo.ca](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- 📄 **Query Rewriting for Retrieval-Augmented Large Language Models**, Ma et al. (Advanced). Studies rewrite-then-retrieve pipelines and training a small dedicated rewriter. (link unverified)

## Next

[06.06 — Citations and Grounding](../06-citations-and-grounding/README.md)
