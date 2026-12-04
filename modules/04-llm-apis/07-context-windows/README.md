# 04.07 — Context Windows and Context Management
> Prerequisites: [04.06](../06-cost-latency-retries-caching/README.md) | Time: 1 h | Requires: local (Ollama)
> Library versions: ollama 0.6.4

## Learning Objectives

You will be able to:

1. Explain the context window and why every request's tokens count against it and the bill.
2. Show why long conversations grow request size linearly and total cost quadratically.
3. Implement sliding-window and summarization strategies, and pin facts that summaries lose.
4. Probe whether a model uses information placed at different positions in a long prompt.

## Connecting to What You Know

The context window is the model's working memory: a hard limit on tokens per request,
covering the system prompt, history, documents, and the reply. Exceed it and the request fails
or the provider silently truncates. Managing it is cache eviction: decide what to drop, what to
compress, and what must never be evicted.

Two more parallels help:

- **Stateless HTTP and session state.** The model keeps no state between calls (04.02). Your
  application is the session store, and it re-sends the session with every request, like a
  client that sends its whole cart on every page load. Context management is deciding how big
  that payload may get.
- **Fixed-size buffers.** A request buffer with a hard maximum forces you to choose: reject,
  truncate, or compress. The same three choices apply here, and silent truncation is as
  dangerous as it is for any buffer.

## The Big Idea (Plain English)

A support rep works a long case at a small desk. Only so many pages fit on the desk at once.
Every time the customer calls back, the rep must lay the relevant pages out again before
answering, because the rep has no memory of earlier calls; the desk is all they know.

As the case file grows, the rep has to choose. Option one: keep only the newest pages on the
desk and drop the oldest into a drawer the rep never opens (a sliding window). Option two: ask
a colleague to write a short note summarizing the old pages, and keep that note plus the newest
pages (summarization). Option three: keep a small sticky note on the desk with the facts that
must never be lost, like the customer's name and order number (pinned facts). Each option has
a price. Dropping pages forgets things. A colleague's note takes time to write and can leave out
exactly the detail you needed. And if the order number isn't on the desk, the rep can't help,
however good the note sounds.

A bigger desk helps, but it is not free: a bigger desk takes more time to scan, costs more to
rent on every call, and pages in the middle of a crowded desk get overlooked more often than
pages at the edges.

Where the analogy breaks down: a human rep who can't find the order number says "I don't have
it". A language model, asked for an order number it can't see, often produces one anyway,
because its job is to continue the text plausibly, and an order number is a plausible
continuation. Also, the "desk" is not just space: the model compares every token on it with
every other token, so the work grows faster than the number of pages.

## Where You've Seen This

Long chat sessions in assistants start "forgetting" early details, which is the application
dropping or summarizing old turns. Customer-support bots summarize long tickets before handing
them to a human. RAG systems (Module 06) choose which document chunks fit into the window.

## How It Actually Works

### The problem

The conversation in `main.py` starts with "Hi, I'm Dana. My order is HP-482913", followed by
twelve rounds of gear questions. With every message sent, the request is 1,069 tokens. Now
impose a 600-token budget, a realistic stand-in for a small local context or a cost limit, and
ask "What is my order number?". Both budget strategies in Run It answered `123456789`. The
model didn't refuse or say it didn't know. It produced a confident, wrong, plausible-looking
answer. A support bot doing this would look up the wrong order. That one result contains the
whole lesson: the window is finite, what you leave out is gone, and the model fills gaps with
invention.

### Intuition, built step by step

**Step 1: the model only sees one request.** Each call is independent (04.02). "Memory" in a
chat product is the application re-sending the earlier messages. Whatever is not in this
request does not exist for the model.

**Step 2: the request has a hard size limit.** The **context window** is the maximum number of
tokens the model can process in one request, counting input *and* the output it generates.
If the system prompt, history, documents, and question take 7,900 of an 8,192-token window,
the reply can be at most 292 tokens long.

**Step 3: the limit comes from attention.** In a Transformer (03.04, 03.05) every token
attends to every earlier token: for each of *n* positions, the model computes a score against
each other position. That is about *n* × *n* scores per attention head per layer.

| context length *n* | scores per head per layer (*n*²) | relative work |
|---|---|---|
| 1,000 | 1,000,000 | 1× |
| 8,000 | 64,000,000 | 64× |

Eight times the context is 64 times the attention work during prefill. During decode, each new
token attends to all *n* earlier tokens, so every output token also gets more expensive as the
context grows.

**Step 4: the limit also comes from memory.** To avoid recomputing earlier tokens on every
decode step, the model keeps a **KV cache** (03.06): for every token, every layer stores a key
vector and a value vector. Memory for one request is:

```text
KV bytes = 2 × layers × kv_heads × head_dim × bytes_per_number × tokens
```

- `2` counts the key and the value.
- `layers` is the number of Transformer layers; `kv_heads` is the number of key/value heads
  per layer; `head_dim` is the length of each vector.
- `bytes_per_number` is 2 for 16-bit numbers.
- `tokens` is the context length in tokens. Everything else is fixed by the model, so memory
  grows linearly with context.

For an **illustrative** small-model configuration (28 layers, 2 KV heads, head dimension 128,
16-bit numbers), one token costs 2 × 28 × 2 × 128 × 2 = 28,672 bytes, or 28 KiB. An 8,192-token
context needs 28,672 × 8,192 = 234,881,024 bytes = 224 MiB, and a 32,768-token context needs
896 MiB, per concurrent request. For an **illustrative** larger configuration (80 layers, 8 KV
heads, head dimension 128), one token costs 327,680 bytes (320 KiB), and a 131,072-token context
needs 40 GiB. This is why windows have limits, why long-context requests cost more, and why
Ollama defaults to a context far smaller than the model's maximum.

**Step 5: so context is a budget you allocate.** Given a finite window, you decide how many
tokens go to each part of the request, just as you'd split a memory budget among caches.

```mermaid
flowchart LR
    subgraph W["context window (one request)"]
        S[system prompt] --> P[pinned facts] --> D[retrieved documents] --> H[conversation history] --> Q[current question] --> A[reserved for the answer]
    end
```

*What to notice:* the answer's tokens live in the same window as the input, so you must reserve
room for them before filling the rest.

### Precise definition

A **token budget** for one request is:

```text
system + pinned + documents + history + question + answer_reserve + margin ≤ window
```

- `window` is the model's context length as configured (for Ollama, `num_ctx`).
- `answer_reserve` is the `max_tokens` you allow for the reply.
- `margin` absorbs token-count error. This lesson's `approx_tokens()` estimates four characters
  per token plus four tokens per message; real tokenizers (03.01) differ, so keep a margin of
  roughly 5–10% when you estimate rather than count.
- `history` is whatever is left. It is the flexible part, which is why strategies focus on it.

**Worked example: a budget (illustrative sizes).** An 8,192-token window, with a 5% margin
(0.05 × 8,192 = 409.6, round up to 410):

| part | tokens |
|---|---|
| system prompt | 600 |
| pinned facts | 150 |
| retrieved documents (4 chunks × 700) | 2,800 |
| current question | 150 |
| answer reserve | 1,000 |
| margin | 410 |
| history (what's left) | 8,192 − 600 − 150 − 2,800 − 150 − 1,000 − 410 = 3,082 |

At about 83 tokens per turn (the typical turn size after the first in this lesson's conversation), 3,082 tokens
hold about 37 turns. Turn 38 forces a strategy decision.

### Worked example: why total tokens grow quadratically

Model a conversation where each request carries a fixed part *F* (system prompt and question)
plus *m* tokens per turn of history. At turn *t*, the request is:

```text
request(t) = F + m × t
```

That is linear: each turn adds *m* tokens. You pay for every request, so after *n* turns you
have paid for:

```text
total(n) = request(1) + request(2) + ... + request(n)
         = n × F + m × (1 + 2 + ... + n)
         = n × F + m × n(n + 1) / 2
```

The sum 1 + 2 + … + n equals n(n + 1)/2: write the list forwards and backwards, add them
pairwise, and each of the *n* pairs sums to n + 1, so the doubled sum is n(n + 1). Check with
n = 13: 1 + 2 + … + 13 = 91, and 13 × 14 / 2 = 91. The *n*² inside n(n + 1)/2 is what makes the
total quadratic.

With **illustrative** round numbers *F* = 50 and *m* = 80:

| turns *n* | 1 + … + n | request(n) = 50 + 80n | total(n) = 50n + 80 × (1 + … + n) |
|---|---|---|---|
| 1 | 1 | 130 | 130 |
| 5 | 15 | 450 | 1,450 |
| 10 | 55 | 850 | 4,900 |
| 13 | 91 | 1,090 | 7,930 |
| 100 | 5,050 | 8,050 | 409,000 |

Compare the real numbers from `main.py`, which uses the actual messages:

| turns so far | tokens in this request | tokens billed so far |
|---|---|---|
| 1 | 85 | 85 |
| 5 | 429 | 1,295 |
| 10 | 841 | 4,684 |
| 13 | 1,087 | 7,703 |

The shape matches: the request size grows by about 80 to 90 tokens a turn, and the running total
grows much faster. In the real data the fixed part is 46 tokens (system prompt 28, question 18)
and the first turn is shorter than the rest, which is why its numbers sit a little below the
model. At 100 turns, the model's total of 409,000 tokens is about 3,100 times the first request
and about 51 times the last one. A 100-turn session costs thousands of times a single short
request. The last request alone, 8,050 tokens, would overflow an 8,192-token window two turns
later, and a 2,048-token window at turn 25.

### Strategies

```mermaid
flowchart TB
    H[full history] --> A["sliding window: keep the newest turns that fit"]
    H --> B["summarize old turns + keep recent turns"]
    H --> C["pin key facts (IDs, names, amounts) outside the summary"]
    A --> X["cheap; forgets early facts"]
    B --> Y["one extra call; summaries lose details"]
    C --> Z["small, reliable; you choose what matters"]
```

*What to notice:* none of these is free. Each trades cost, latency, or recall.

| strategy | how it works | cost | what it loses | use when |
|---|---|---|---|---|
| **truncation** | cut the request at the limit, often from the start | none | whatever was cut, often the system prompt | never silently; only as a last resort you chose |
| **sliding window** | keep the system prompt plus the newest messages that fit | none | everything older than the window | recent turns carry the task (casual chat) |
| **summarization** | replace old turns with a model-written summary, keep recent turns | one extra model call, plus latency | details the summary paraphrased or dropped | long sessions where the gist matters |
| **pinned facts / entity memory** | keep a small list of key facts (IDs, names, amounts) outside the summary | a few tokens; code to extract facts | nothing you pinned; anything you didn't | identifiers and amounts must survive |
| **retrieval** | store old turns or documents outside the window and fetch only the relevant ones per question (Module 06) | an index and a search per request | items the search fails to find | large histories or document sets |

**Entity memory** is a variant of pinning: the application keeps a structured record of the
entities in the conversation (customer: Dana; order: HP-482913) and updates it as turns arrive.
It is the same idea as keeping key fields in typed columns instead of only in a free-text notes
field.

### Measured: does the assistant still know the order number from turn 1?

| strategy | tokens | answer | correct |
|---|---|---|---|
| everything (over budget) | 1,069 | HP-482913 | yes |
| sliding window | 569 | 123456789 | **no** |
| summary + recent turns | 230 | 123456789 | **no** |

Both budget strategies lost the fact, and the model then **invented** an order number instead
of saying it didn't know. The summary read: "The assistant recommends that Dana test the gear
at home first…", which drops the order number entirely despite the instruction to keep it.
That's why exercise 3 pins identifiers outside the summary and checks they survive.

Reading the numbers: the sliding window kept 14 messages (the system prompt and the newest 13),
all of them gear questions and answers; the turn with the order number was the first to go.
The summary strategy used 230 tokens in 6 messages (system prompt, summary, and the 4 newest
messages). It kept "Dana" but not "HP-482913". Summaries keep what the summarizing model judges
central, and twelve rounds of gear advice outweighed one identifier.

```mermaid
sequenceDiagram
    participant App
    participant LLM
    App->>LLM: summarize old turns (keep names and order numbers)
    LLM-->>App: summary (order number missing)
    Note over App: pinned facts check: "HP-482913" not in summary, so add "Pinned: HP-482913"
    App->>LLM: system + summary + pinned facts + recent turns + question
    LLM-->>App: answer using the pinned order number
```

*What to notice:* the check that a pinned fact survived is plain string matching in your code,
not a request to the model to be careful.

### Why models invent missing facts

The model was trained to produce likely continuations of text. In training data, the text after
"What is my order number? Reply with just the order number." is almost always an order number,
not "I don't know". With the real number absent, the most likely continuation is still
*something shaped like* an order number, so the model writes one. `123456789` is the kind of
placeholder that appears in countless examples and forms. This is called a **hallucination**:
fluent output not supported by the input. The instruction "reply with just the order number"
makes it worse, because it rules out the refusal.

Three defenses, in order of reliability: keep the fact in context (pinning); give the model an
explicit way out ("if it isn't in the conversation, reply `not provided`", Experiment 1); and
validate the answer in code, for example that the order number matches the `HP-` format and
exists in your order system (04.04).

### Position effects

Research on long contexts ("lost in the middle") found that models use information at the
start and end of a long prompt more reliably than in the middle. In this run, the 1.5B model
found a planted fact in a 1,026-token document at all three positions. That document is short;
the effect grows with length and varies by model. One probe proves nothing, so measure on your
own documents and lengths before trusting long contexts.

Practical consequences: put instructions and the question near the end of a long prompt, put the
most relevant retrieved documents first or last rather than in the middle, and send fewer,
better documents rather than more.

**Ollama note:** Ollama runs each model with a default context length (often 2,048–8,192 tokens
depending on version and model) much smaller than the model's maximum. Raise it with the
`num_ctx` option when you need long prompts; larger contexts use more memory.

### Why it is designed this way

- **Why not an unlimited window?** Attention work grows with *n*² in prefill and KV memory
  grows with *n*. A fixed window bounds memory and latency per request, the same reason servers
  cap request body size.
- **Why does the application, not the model, manage history?** Keeping the model stateless
  makes it simple to scale and cache (04.06), and it puts the decision about what matters in
  code you can test. The cost is that every application must solve context management itself.
- **Why not always summarize?** Summaries cost a model call, add latency, and lose details
  unpredictably. A sliding window is free and predictable. Many systems combine them: pinned
  facts, a summary of the old part, and the recent turns verbatim.
- **Why not just use a long-context model?** It postpones the problem rather than solving it:
  cost and latency still grow per request, and recall in the middle can drop. Retrieval sends
  only what the question needs.

### Variants and related ideas

- **Provider-side context caching** (04.06): repeated prefixes such as a long system prompt are
  billed at a discount. It cuts cost, not window usage.
- **Automatic compaction** in agent frameworks (Module 08): the framework summarizes when the
  window fills. Check what it keeps.
- **Hierarchical summaries**: summaries of summaries for very long sessions; each level loses more.
- **Retrieval-augmented generation** (Module 06): choosing what enters the window per question.

### Failure modes and limits

- **Silent truncation**: the server drops the start of the prompt, often the system prompt.
  Recognize it when the model suddenly ignores its instructions on long inputs.
- **Lost identifiers**: summaries drop or alter IDs and amounts. Recognize it with a check like
  exercise 3's pinned-fact test.
- **Invented answers**: missing facts produce plausible fakes. Validate formats and look up IDs.
- **Over-trusting a large window**: an advertised window is not proof of good recall at that
  length. Measure at your real lengths and positions.
- **When not to manage context**: short, single-turn requests that always fit. Adding a
  summarizer there adds cost and failure modes for no benefit.

### Check your understanding

1. A model has an 8,192-token window. Your prompt is 7,800 tokens and you set `max_tokens=1000`.
   What happens, and what should you change?

   <details><summary>Answer</summary>

   Input and output share the window, so only 392 tokens remain for the reply. Depending on the
   server, the request fails, the reply is cut off, or the prompt is truncated. Shrink the input
   (strategy or fewer documents) or raise the window if the model and memory allow.

   </details>

2. Using `total(n) = n × F + m × n(n + 1)/2` with F = 50 and m = 80, how many tokens do 20 turns
   cost in total?

   <details><summary>Answer</summary>

   1 + … + 20 = 20 × 21 / 2 = 210. Total = 20 × 50 + 80 × 210 = 1,000 + 16,800 = 17,800 tokens.

   </details>

3. Doubling the context from 4,000 to 8,000 tokens multiplies attention scores per head per
   layer by how much? And KV cache memory?

   <details><summary>Answer</summary>

   Attention scores go from 16,000,000 to 64,000,000, four times. KV cache memory grows
   linearly, so it doubles.

   </details>

4. Why did both budget strategies answer `123456789` instead of "I don't know"?

   <details><summary>Answer</summary>

   The order number was no longer in the context, and the model continues text plausibly. The
   instruction "reply with just the order number" makes an order-shaped string the likely
   continuation and rules out a refusal. Pinning the fact, allowing "not provided", and
   validating the format in code are the defenses.

   </details>

5. Which strategy would you choose for a 200-turn support session where the customer's order
   number, address, and refund amount must survive, and why?

   <details><summary>Answer</summary>

   Pinned facts (or entity memory) for the order number, address, and amount, plus a summary of
   older turns and the recent turns verbatim. Pinning guarantees the identifiers survive;
   the summary keeps the gist at low token cost.

   </details>

## Code Walkthrough

- `approx_tokens()` estimates four characters per token plus four tokens of per-message overhead. Use the real tokenizer (03.01) when you need precision.
- `sliding_window()` walks the history newest-first and keeps messages until the budget would be exceeded.
- `summarize_then_window()` asks the model for a two-sentence summary of everything but the last four messages, then rebuilds the context as system prompt + summary + recent turns.
- Step 3 inserts a fact paragraph at the start, middle, or end of the field guide and asks for it.

## Run It

```bash
uv run python modules/04-llm-apis/07-context-windows/main.py
```

Output (captured in CI with `qwen2.5:1.5b`):

```text
[Step 2] Fit a 600-token budget, then ask about turn 1
------------------------------------------------------------------------
  strategy                  tokens  messages  answer     correct
  ------------------------  ------  --------  ---------  -------
  everything (over budget)  1069    27        HP-482913  yes
  sliding window            569     14        123456789  no
  summary + recent turns    230     6         123456789  no
  summary used                 Summary of earlier conversation: The assistant recommends that Dana test the gear at home first and pack a backup plan in case the weather turns.

[Step 3] Position matters: the same fact at the start, middle, or end
------------------------------------------------------------------------
  fact position  doc tokens  answer  found
  -------------  ----------  ------  -----
  start          1026        4417    yes
  middle         1026        4417    yes
  end            1026        4417    yes
```

## Experiment

1. Add "If the order number isn't in the conversation, say 'not provided'" to `SYSTEM`. Does the model stop inventing?
2. Use your exercise 3 `compact()` with `pinned=["HP-482913", "Dana"]` in step 2. Does the answer become correct?
3. Repeat step 3 with the field guide pasted five times (about 5,000 tokens) and `options={"num_ctx": 8192}`. Does the middle position still work?
4. Lower `BUDGET_TOKENS` to 300. At what budget does the summary strategy start dropping recent turns too?

## Exercises

Open `exercises.py`.

1. **Easy:** `estimate_tokens(messages)`.
2. **Medium:** `fit_to_budget(messages, budget, count)`: drop the oldest turns but never the system prompt or the current question.
3. **Hard:** `compact(messages, keep_recent, summarize, pinned)`: summarize old turns and pin facts the summary dropped.

```bash
uv run pytest modules/04-llm-apis/07-context-windows --target=exercises
```

## Common Pitfalls

- **Silent truncation.** Some servers drop the start of an over-long prompt, often your system prompt. Count tokens yourself.
- **Trusting summaries with identifiers.** They paraphrase; IDs, amounts, and names get lost or changed. Pin them.
- **Models inventing missing facts.** When context is missing, ask for "unknown" explicitly and validate formats (04.04).
- **Assuming a large advertised window is used well.** Measure recall at your actual lengths and positions.
- **Forgetting the answer shares the window.** Reserve `max_tokens` before filling the rest with history and documents.
- **Dropping the system prompt in a sliding window.** Always keep system messages and the current question; trim only the middle (exercise 2).
- **Raising `num_ctx` without checking memory.** KV cache memory grows linearly with context, per concurrent request.

## Industry Reality Check

- **Established:** sliding windows, summarization, and pinned facts or entity memory for long conversations, and token budgeting per request.
- **Emerging:** very long contexts (hundreds of thousands of tokens), provider-side context caching, and automatic context compaction in agent frameworks.
- **Likely hype:** "long context replaces retrieval." Stuffing everything into the window costs more on every call and can still miss facts; retrieval (Module 06) sends only what's relevant.

## Key Takeaways

- Every request carries its whole context, which counts against the window and the bill.
- Conversations grow request size linearly and total tokens quadratically.
- Sliding windows forget early facts, and summaries drop details; both failed on the order number here.
- Pin identifiers outside summaries, and ask for "unknown" so the model doesn't invent facts.
- Measure long-context recall on your own lengths and positions.

## Go Deeper

- 📄 **Lost in the Middle: How Language Models Use Long Contexts**, Liu et al., 2023 (Intermediate). The study behind position effects. [arxiv.org](https://arxiv.org/abs/2307.03172)
- 🛠 **Ollama FAQ: How can I specify the context window size?**, Ollama (Beginner). Setting `num_ctx` for local models. [docs.ollama.com](https://docs.ollama.com/faq)
- 📄 **Effective context engineering for AI agents**, Anthropic (Intermediate). Practical strategies for deciding what goes into the window. [anthropic.com](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

## Next

[05.01 — Generating Embeddings](../../05-embeddings-vector-search/01-generating-embeddings/README.md)
