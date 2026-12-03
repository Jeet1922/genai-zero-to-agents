# 04.03 — Streaming Responses
> Prerequisites: [04.02](../02-system-prompts-and-conversations/README.md) | Time: 40 min | Requires: local (Ollama)
> Library versions: ollama 0.6.4

## Learning Objectives

You will be able to:

1. Stream a reply chunk by chunk with `llm.stream()` and `llm.astream()`.
2. Measure time to first token (TTFT) and total time, and explain why they differ.
3. Run several streams concurrently with asyncio.
4. Process streams safely: collecting, timing, and cutting at stop sequences across chunk boundaries.

## Connecting to What You Know

Streaming is chunked transfer for model output: the server sends each piece as soon as it's
generated instead of buffering the whole reply. In Python it's an iterator (01.02) or async
iterator (01.07) of text chunks. Total generation time doesn't change; what changes is how soon
the user sees something, the same reason pages render progressively.

## The Big Idea (Plain English)

A typist reading you a letter can wait until the whole page is done, or read each word as it's
typed. Reading as it goes doesn't make the letter shorter. It means you start listening right
away and can interrupt if it's going wrong.

## Where You've Seen This

Every chat interface streams; text appearing word by word is the stream. Voice assistants start
speaking before the full answer exists. Backends stream to browsers over Server-Sent Events,
which Module 14 builds.

## How It Actually Works

```mermaid
sequenceDiagram
    participant U as user
    participant App
    participant LLM
    App->>LLM: request (stream=true)
    Note over LLM: process prompt (prefill)
    LLM-->>App: chunk 1 (TTFT: 0.41 s)
    App-->>U: show "1. Ensure"
    LLM-->>App: chunk 2 ... chunk 49
    App-->>U: append each
    Note over App: total 1.95 s
```

*What to notice:* TTFT is mostly **prefill**, processing the prompt. After that, chunks arrive
at the model's generation speed (here about 130 characters per second).

| Measure | Streaming | Non-streaming |
|---|---|---|
| time until the user sees anything | 0.41 s | 1.60 s |
| total time | 1.95 s | 1.60 s |

Streaming saved the user 1.19 s of staring at nothing. Total time was similar (each run varies).

**Same prompt, same temperature 0, different text.** In this run the streamed and non-streamed
replies were *not* identical. 03.07 explains why: floating-point arithmetic differs across
runs, and one different token changes everything after it. Never assert exact text in tests.

### Concurrency

`astream` returns an async iterator, so `asyncio.gather` can run two streams together. With
cloud APIs both stream in parallel. A local Ollama server may queue them: here stream A took
1.22 s and B 2.52 s, and the total (2.53 s) shows B waited for A. `OLLAMA_NUM_PARALLEL` controls
this, at the cost of memory.

### Stop sequences across chunks

Chunk boundaries are arbitrary: a stop marker like `<END>` can arrive as `<EN` + `D>`. Code that
checks each chunk alone misses it. Exercise 3 buffers just enough text (the length of the
longest stop sequence minus one) to be sure, and emits everything else immediately.

## Code Walkthrough

- `stream_and_time()` records `time.perf_counter()` before the first `next()` and at the first chunk, and prints each chunk with `flush=True` so it appears immediately.
- `OllamaProvider.stream()` (in `common/llm`) calls the SDK with `stream=True` and yields `part.message.content`. The OpenAI and Anthropic adapters yield the same plain strings, so lessons never see provider event formats.
- `two_streams()` consumes two `astream` iterators with `async for` inside `asyncio.gather`.

## Run It

```bash
uv run python modules/04-llm-apis/03-streaming/main.py
```

Output (captured in CI with `qwen2.5:1.5b`):

```text
[Step 1] Stream the reply as it is generated
------------------------------------------------------------------------
  1. Ensure the tent is properly sealed with airtight zippers and rainflys.
2. Use a tent with a good waterproof rating.
3. Place the tent in a sheltered area or under a canopy to minimize rain exposure.
  chunks received              49
  time to first token          0.41 s
  total time                   1.95 s
  chars per second             131

[Step 2] The same request without streaming
------------------------------------------------------------------------
  time until anything is shown 1.60 s
  same text as the stream?     False
  perceived wait saved         1.19 s

[Step 3] Two streams at once with asyncio
------------------------------------------------------------------------
  stream A                     1.22 s
  stream B                     2.52 s
  wall time for both           2.53 s
```

## Experiment

1. Make the system prompt ten times longer (paste the field guide into it). How do TTFT and total time change?
2. Set `OLLAMA_NUM_PARALLEL=2` before starting `ollama serve` and rerun step 3.
3. Print `repr(chunk)` instead of the chunk. How big is a typical chunk? Is it a token?
4. Stop the stream after 50 characters (`break` in the loop). Does the server stop generating?

## Exercises

Open `exercises.py`.

1. **Easy:** `collect(chunks)`.
2. **Medium:** `measure(chunks, clock)` with an injected clock.
3. **Hard:** `stop_at(chunks, stops)`: stop sequences split across chunk boundaries, emitting as early as possible.

```bash
uv run pytest modules/04-llm-apis/03-streaming --target=exercises
```

## Common Pitfalls

- **Forgetting `flush=True` or buffering in a proxy.** The stream works but arrives all at once.
- **Validating JSON mid-stream.** Partial JSON is invalid until the end. Validate after the stream completes, or use an incremental parser.
- **Exact-text assertions.** Outputs vary between runs, even at temperature 0.
- **Ignoring client disconnects.** When a user closes the tab, stop consuming (and cancel the request) or you keep paying for tokens nobody reads.

## Industry Reality Check

- **Established:** streaming for every user-facing chat, and TTFT as a key latency metric next to total time.
- **Emerging:** streaming structured output and tool calls, with partial objects updated as tokens arrive.
- **Likely hype:** "streaming makes the model faster." Total time is the same; only perceived latency improves.

## Key Takeaways

- Streaming yields text chunks as they're generated, as an iterator or async iterator.
- TTFT is mostly prompt processing; here 0.41 s versus 1.60 s to show a non-streamed reply.
- Total generation time is about the same either way.
- Identical requests can return different text, even at temperature 0.
- Stop sequences and parsing must handle arbitrary chunk boundaries.

## Go Deeper

- 🛠 **Ollama API: streaming responses**, Ollama (Beginner). The newline-delimited JSON stream format. [github.com](https://github.com/ollama/ollama/blob/main/docs/api.md#generate-a-chat-completion)
- 🛠 **Streaming Messages**, Anthropic documentation (Intermediate). Server-sent event types for a production streaming API. [docs.anthropic.com](https://docs.anthropic.com/en/docs/build-with-claude/streaming)
- 🛠 **Server-sent events**, MDN Web Docs (Beginner). The browser-side protocol Module 14 uses to stream to users. [developer.mozilla.org](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events)

## Next

[04.04 — Structured Outputs](../04-structured-outputs/README.md)
