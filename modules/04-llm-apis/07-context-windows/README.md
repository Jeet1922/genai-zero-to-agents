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

## The Big Idea (Plain English)

A support rep reading a customer's file can only hold so many pages in front of them. For a
long case they keep the first page with the key facts, skim old pages into a short note, and
keep the latest pages in full. If the note-taker forgets to copy the order number, the rep
can't help, however good the note sounds.

## Where You've Seen This

Long chat sessions in assistants start "forgetting" early details, which is the application
dropping or summarizing old turns. Customer-support bots summarize long tickets before handing
them to a human. RAG systems (Module 06) choose which document chunks fit into the window.

## How It Actually Works

### Growth

| turns so far | tokens in this request | tokens billed so far |
|---|---|---|
| 1 | 85 | 85 |
| 5 | 429 | 1,295 |
| 10 | 841 | 4,684 |
| 13 | 1,087 | 7,703 |

Each turn resends everything (04.02), so request size grows linearly and the running total
grows quadratically. A 100-turn session can cost hundreds of times a single request.

**Ollama note:** Ollama runs each model with a default context length (often 2,048–8,192 tokens
depending on version and model) much smaller than the model's maximum. Raise it with the
`num_ctx` option when you need long prompts; larger contexts use more memory.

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

### Position effects

Research on long contexts ("lost in the middle") found that models use information at the
start and end of a long prompt more reliably than in the middle. In this run, the 1.5B model
found a planted fact in a 1,026-token document at all three positions. That document is short;
the effect grows with length and varies by model. One probe proves nothing, so measure on your
own documents and lengths before trusting long contexts.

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
- 🛠 **Ollama FAQ: How can I specify the context window size?**, Ollama (Beginner). Setting `num_ctx` for local models. [github.com](https://github.com/ollama/ollama/blob/main/docs/faq.md)
- 📄 **Effective context engineering for AI agents**, Anthropic (Intermediate). Practical strategies for deciding what goes into the window. [anthropic.com](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

## Next

05.01 — Generating Embeddings (Module 05, coming next)
