# Module 04 — Working with LLM APIs

Calling language models from code the way production systems do: through one provider
abstraction, with system prompts and conversation state, streaming, validated structured
output, measured prompts, retries, caching, cost estimates, and context management.

**Time:** about 7 hours · **Runs on:** local (Ollama), cloud optional · **Install:** `make setup MODULE=04` (or `uv sync --inexact --group python --group llm --group nlp`), then `ollama pull qwen2.5:3b`

**About the sample output:** CI captures every "Run It" block with `qwen2.5:1.5b`, so all lessons
finish on a 4-core CPU runner. The course default is the larger `qwen2.5:3b`. Your numbers will
differ, and comparing them is part of the exercise.

## Learning objectives

By the end of this module you will be able to:

- Call Ollama, OpenAI, and Anthropic through one `LLMProvider` Protocol, and switch with configuration.
- Write system prompts, manage multi-turn state, and stream replies with measured time to first token.
- Produce Pydantic-validated structured output with bounded retries, and know what constrained decoding does and doesn't guarantee.
- Compare prompt variants on labeled data by accuracy, latency, and tokens.
- Estimate cost, measure latency percentiles, retry with jittered backoff, and cache safely.
- Keep long conversations inside a token budget without losing critical facts.

## Lessons

| ID | Lesson | What you build | Time | Requires |
|---|---|---|---|---|
| 04.01 | [Chat Completions Through One Provider Abstraction](01-chat-completions/README.md) | A raw HTTP call, then the same call through `common.llm` | 1 h | Local |
| 04.02 | [System Prompts, Roles, and Conversation State](02-system-prompts-and-conversations/README.md) | A `Conversation` class and system-prompt comparisons | 45 min | Local |
| 04.03 | [Streaming Responses](03-streaming/README.md) | Streamed replies with TTFT measurement; stop-sequence handling | 40 min | Local |
| 04.04 | [Structured Outputs](04-structured-outputs/README.md) | Validated ticket triage with retries; constrained decoding | 1 h | Local |
| 04.05 | [Prompt Engineering, Measured](05-prompt-engineering/README.md) | Four prompt variants scored: 33% → 100% | 1 h 15 min | Local |
| 04.06 | [Cost, Latency, Rate Limits, Retries, and Caching](06-cost-latency-retries-caching/README.md) | Percentiles, a cost model, tenacity retries, a disk cache | 1 h | Local |
| 04.07 | [Context Windows and Context Management](07-context-windows/README.md) | Sliding window and summarization strategies, measured | 1 h | Local |

## Industry Reality Check

- **Established:** a thin internal abstraction over providers, validated structured output, retries with backoff, and prompts evaluated on labeled sets.
- **Emerging:** OpenAI-compatible endpoints as a common format, provider-side prompt caching and conversation state, constrained decoding everywhere, and reasoning models that change prompt-engineering advice.
- **Likely hype:** "prompt engineering is dead" and "prompt engineering is a magic skill". Both miss the point: prompts are part of your system, and you treat them like code, with tests and measurements.

## Next module

[Module 05 — Embeddings and Vector Search](../05-embeddings-vector-search/README.md)
