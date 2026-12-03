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

Imagine asking a typist to type a letter for you while you wait. The typist first reads your
notes from start to finish, then types one word at a time, left to right, and cannot type
word ten before word nine. You have two ways to receive the letter. You can wait until the
whole page is done and get it in one go. Or you can stand behind the typist and read each word
as it appears.

Follow the second option through. Reading the notes takes a moment, so the first word appears
after a short pause; that pause is the same in both options. After that, words appear at the
typist's steady pace. The letter is done at about the same moment either way, so watching does
not make the typist faster. What changes is your experience: you start reading almost at once,
and if the letter goes in the wrong direction you can say "stop" after the first line instead
of after the whole page. That is **streaming**: the server sends each piece of the reply as
soon as the model produces it.

The analogy breaks down in three places. A typist hands you whole words; a stream hands you
**chunks** whose boundaries are arbitrary, sometimes half a word and sometimes several words,
so your code cannot assume a chunk means anything on its own. A typist asked twice for the same
letter produces the same letter; a model may not, even with identical settings, so the streamed
and non-streamed replies in Run It differ. And when you say "stop", a typist stops at once; a
server only stops if your code actually closes the connection, and it may already have
generated a few extra tokens.

## Where You've Seen This

Every chat interface streams; text appearing word by word is the stream. Voice assistants start
speaking before the full answer exists. Backends stream to browsers over Server-Sent Events,
which Module 14 builds.

## How It Actually Works

### The problem: a blank screen for the whole generation

In Run It step 2, the non-streaming call took 1.60 s before anything could be shown. That is a
short reply from a small local model. A long answer from a large model can take tens of seconds,
and during that time a non-streaming app shows a spinner and nothing else. Users read a frozen
screen as a broken app, and they cannot stop a bad answer early. Meanwhile the first words of
the reply existed after 0.41 s; the app just was not allowed to see them.

### Intuition, built step by step

**Step 1: generation is a loop.** As 03.06 showed, a model produces a reply one token at a time:
predict a token, append it, predict the next. Each token exists the moment its step finishes.

**Step 2: the slow part has two phases.** **Prefill** processes the whole prompt in one pass
(04.01) before the first output token exists. **Decode** then runs one step per output token.
Prefill time grows with prompt length; decode time grows with reply length.

**Step 3: a non-streaming server waits for the loop to finish.** It collects all tokens, turns
them into text, and sends one JSON body. Your first byte arrives after prefill plus all of
decode.

**Step 4: a streaming server sends as it goes.** After each decode step (or every few steps),
it writes the new text to the still-open HTTP response. Your first byte arrives after prefill
plus one decode step.

**Step 5: your code consumes an iterator.** In Python the SDK hides the network reading behind
an iterator (01.02) or async iterator (01.07). `llm.stream()` yields plain strings, one per
chunk, and `"".join(...)` of all chunks is the full reply.

### Precise definitions: the three latency numbers

Let *t₀* be the moment you send the request, *t₁* the moment the first non-empty chunk arrives,
*t_end* the moment the last chunk arrives, and *N* the number of chunks.

- **Time to first token (TTFT)** = *t₁* − *t₀*. It includes network time, any queueing at the
  server, model loading if the model was not in memory, prefill, and the first decode step.
- **Inter-token latency (ITL)**, also called time per output token, is the average gap between
  chunks during decode: (*t_end* − *t₁*) / (*N* − 1). Its inverse is the generation speed in
  chunks per second.
- **Total time** = *t_end* − *t₀* = TTFT + (*N* − 1) × ITL.

Prompt length mostly moves TTFT. Reply length mostly moves total time. Model size and hardware
move both. For a non-streaming call, the user's wait is the total time, because nothing is shown
until the end.

#### Worked timeline from Run It

Run It step 1 reported 49 chunks, TTFT 0.41 s, and total time 1.95 s.

| Quantity | Calculation | Value |
|---|---|---|
| decode span | 1.95 − 0.41 | 1.54 s |
| gaps between chunks | 49 − 1 | 48 |
| ITL | 1.54 / 48 | about 0.032 s (32 ms) |
| chunks per second | 48 / 1.54 | about 31 |
| check total | 0.41 + 48 × 0.032 | about 1.95 s |
| characters per second | about 200 characters / 1.54 s | about 130 (the script printed 131) |

```mermaid
gantt
    title Run It step 1 versus step 2 (seconds, from the printed values)
    dateFormat x
    axisFormat %S.%L
    section streaming
    request to first chunk (TTFT 0.41 s) :a1, 0, 410
    49 chunks arrive, about 32 ms apart :a2, 410, 1950
    section non-streaming
    nothing visible :b1, 0, 1600
```

*What to notice:* the streaming user sees text at 0.41 s, while the non-streaming user sees
nothing until 1.60 s, a perceived saving of 1.19 s even though streaming finished later here.

Why did the streaming run finish later (1.95 s versus 1.60 s)? Each chunk costs a little extra
work: one more network write, one more JSON parse, and one terminal print with `flush=True`.
Runs also vary by tens of milliseconds. Over 49 chunks, small per-chunk costs add up. That is
why the right claim is "streaming does not make generation faster" rather than "streaming is
free".

### The wire formats

Streaming needs an HTTP response that stays open and delivers pieces as they are written. Both
formats below send the body in pieces with **chunked transfer encoding** (the HTTP mechanism for
sending a body of unknown length piece by piece).

**Newline-delimited JSON (NDJSON)** is what Ollama uses. Each line of the body is one complete
JSON object, so a client can parse line by line. These lines are illustrative and abbreviated;
real lines carry more fields, and the numbers are left as `...`:

```text
{"model":"qwen2.5:1.5b","created_at":"...","message":{"role":"assistant","content":"1"},"done":false}
{"model":"qwen2.5:1.5b","created_at":"...","message":{"role":"assistant","content":"."},"done":false}
{"model":"qwen2.5:1.5b","created_at":"...","message":{"role":"assistant","content":" Ensure"},"done":false}
{"model":"qwen2.5:1.5b","created_at":"...","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":...,"eval_count":...,"total_duration":...}
```

The final line has `done: true` and carries the same token counts and durations as the
non-streaming response in 04.01.

**Server-sent events (SSE)** is what the cloud APIs use. SSE is a small text protocol on top of
HTTP: the response has the content type `text/event-stream`, each event is one or more lines
such as `event: <name>` and `data: <payload>`, and a blank line ends each event. These sample
lines are illustrative and abbreviated. An OpenAI-style stream sends a delta per event and ends
with a sentinel:

```text
data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"1."},"finish_reason":null}]}

data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":" Ensure"},"finish_reason":null}]}

data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

An Anthropic-style stream names each event type and wraps text in content blocks:

```text
event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":...}}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"1."}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":...}}

event: message_stop
data: {"type":"message_stop"}
```

The adapters in `common/llm` reduce all three to the same thing, a stream of plain strings:
`OllamaProvider.stream()` yields `part.message.content` when it is non-empty,
`OpenAIProvider.stream()` yields `chunk.choices[0].delta.content` when present, and
`AnthropicProvider.stream()` yields from the SDK's `text_stream`. Everything else in those
events (roles, stop reasons, usage) is dropped.

**Is a chunk a token?** Not necessarily. A server may send one event per decode step, or group
several tokens per event, and one token can be part of a word. Experiment 3 asks you to print
`repr(chunk)` and look.

### Back-pressure

**Back-pressure** is how a slow consumer slows down a fast producer, instead of letting data pile
up without limit. A synchronous Python generator is pull-based: the SDK reads the next line from
the socket only when your loop asks for the next chunk. If your loop does slow work per chunk
(say, a database write), unread data waits in the operating system's socket buffers. When those
fill, TCP flow control stops the server from sending more. Whether the model itself pauses
depends on the server; many keep generating into their own buffer. So the practical rules are:

- Keep per-chunk work small: append, render, and move on.
- If you must do slow work, decouple it with a bounded `asyncio.Queue` between the reader and
  the worker, the same producer-consumer pattern you would use with a message queue.
- In a web backend (Module 14), the browser is the slowest consumer. Proxies that buffer
  responses break streaming entirely; see Common Pitfalls.

### Cancellation

Users close tabs and press "stop". The server only learns about it when the connection closes.

```mermaid
sequenceDiagram
    participant U as user
    participant App
    participant SDK as SDK iterator
    participant S as model server
    App->>S: POST (stream)
    S-->>SDK: chunk, chunk, chunk ...
    SDK-->>App: yield text
    U->>App: stop (or tab closed)
    App->>SDK: break out of loop, generator closed
    SDK->>S: close HTTP connection
    S->>S: notices disconnect, stops decoding
```

*What to notice:* cancellation is a chain; if any link (your loop, the SDK, a proxy) keeps the
connection open, the server keeps generating and, on a cloud API, keeps billing.

In Python, a `break` out of a `for` loop over a generator closes the generator promptly, and the
SDK's cleanup closes the HTTP response. Async generators are different: after a `break` out of
`async for`, the generator is only closed later, when the event loop finalizes it. Wrap it with
`contextlib.aclosing()` to close it at a known point:

```python
from contextlib import aclosing

async with aclosing(llm.astream(messages)) as chunks:
    async for chunk in chunks:
        if user_pressed_stop():
            break
```

Cancelling an `asyncio` task that is inside `async for` raises `CancelledError` at the `await`,
which also unwinds the stream. Expect a few extra tokens to be generated after you stop, because
the server is a little ahead of what you have read.

**Timeouts behave differently too.** HTTP clients usually apply the read timeout to each read,
not to the whole response. A stream that keeps sending chunks does not time out even if it runs
for minutes; a stream that stalls for longer than the timeout does.

### Why streamed and non-streamed text can differ

Run It step 2 printed `same text as the stream? False`, with the same prompt, the same
temperature 0, and the same model. Three effects combine (03.07):

1. Floating-point addition is not associative, so `(a + b) + c` and `a + (b + c)` can differ in
   the last bits. Servers may compute in a different order depending on batch size, hardware
   paths, or which requests are running at the same time.
2. At temperature 0 the server picks the highest-probability token. When two tokens are almost
   tied, a tiny numeric difference flips the choice.
3. Generation is autoregressive: once one token differs, every later token is predicted from a
   different prefix, so the texts diverge for the rest of the reply.

The practical consequence: never assert exact model text in tests. Use `FakeLLM` for
deterministic tests, and check properties (length, format, required facts) for real models.

### Concurrency

`astream` returns an async iterator, so `asyncio.gather` can drive two streams on one thread.
Run It step 3 showed stream A taking 1.22 s and stream B 2.52 s, with 2.53 s of wall time for
both. B's time is about A's time plus its own (2.52 − 1.22 = 1.30 s), which means the local
Ollama server processed them one after the other. `OLLAMA_NUM_PARALLEL` lets it serve several
at once, at the cost of memory. Cloud APIs batch many users' requests on the same hardware, so
concurrent streams there usually overlap, and wall time approaches the slowest single stream.

### Stop sequences across chunks

A **stop sequence** is a marker string at which you want output to end, such as `<END>`.
Because chunk boundaries are arbitrary, `<END>` can arrive as `<EN` + `D>`, and code that checks
each chunk alone misses it. Exercise 3's approach: keep a buffer, and hold back only the last
(longest stop length − 1) characters, because only those could be the start of a stop sequence.

Worked example with `stops=["<END>"]` (length 5, so hold back 4 characters) and chunks
`"Done <EN"` and `"D> extra"`:

| Step | Buffer | Stop found? | Emit | Keep |
|---|---|---|---|---|
| chunk 1 arrives | `"Done <EN"` (8 characters) | no | `"Done"` (the first 8 − 4 = 4) | `" <EN"` |
| chunk 2 arrives | `" <END> extra"` | yes, at position 1 | `" "` | stop the stream |

The caller receives `"Done "`, which is exactly the text before the first stop.

### Why it is designed this way

- **Polling** (ask "anything new?" every 100 ms) wastes requests and adds up to one poll
  interval of delay per update.
- **WebSockets** give a two-way channel, but a chat reply is one-way after the request, and
  WebSockets need extra infrastructure support. SSE and NDJSON are plain HTTP responses, so
  load balancers, authentication, and logging work as usual.
- **NDJSON versus SSE**: NDJSON is the simplest possible format, which suits a local server.
  SSE adds named event types and has a standard browser client with automatic reconnection,
  which suits public APIs and web front ends.
- **The adapter yields plain strings** so lessons never depend on any provider's event names.
  The cost is lost information (usage, stop reason) for streamed calls.

### Variants and related ideas

- **Streaming to a browser** with SSE from a FastAPI backend is Module 14's job.
- **Streaming structured output and tool calls**: providers stream partial JSON for tool
  arguments; clients either wait for the end or use an incremental parser.
- **Voice**: text-to-speech starts on the first sentence while later sentences are still being
  generated.
- **Speculative decoding** is a server technique in which a small, fast model drafts several
  tokens and the large model checks them in one pass. It reduces ITL; it does not change how
  your client consumes the stream.

### Failure modes and limits

- **Buffering in between.** A reverse proxy, a compression middleware, or a missing
  `flush=True` collects chunks and releases them together. The stream works but looks like a
  non-streaming call. Measure TTFT at the client to detect it.
- **Errors after the response starts.** The HTTP status was already 200 when the first chunk
  arrived, so a later failure shows up as an error event or a dropped connection. Your UI must
  handle a partial reply that ends badly.
- **No usage in the stream.** `llm.stream()` yields text only. If you need token counts for
  streamed calls, count them yourself or read them from the provider's final event (some APIs
  send usage only in a final event, or only when asked).
- **Partial JSON.** A half-received JSON object does not parse. Validate after the stream ends.
- **When not to stream**: batch jobs, background extraction, and any call whose output feeds
  code rather than a person. Streaming adds complexity there and saves nothing.

### Check your understanding

1. A stream has TTFT 0.5 s, 101 chunks, and an average ITL of 20 ms. What is the total time,
   and how long would a non-streaming user wait for the same generation?

   <details><summary>Answer</summary>

   Total = 0.5 + (101 − 1) × 0.020 = 0.5 + 2.0 = 2.5 s. A non-streaming user waits about the
   same 2.5 s before seeing anything, versus 0.5 s with streaming.

   </details>

2. You make the system prompt ten times longer. Which of TTFT, ITL, and total time changes
   most, and why?

   <details><summary>Answer</summary>

   TTFT, because prefill must process the whole prompt before the first token. ITL grows only a
   little (each decode step attends to a longer prefix), so total time rises by roughly the
   extra prefill time.

   </details>

3. Why does checking `if "<END>" in chunk` miss some stop sequences, and how much text must you
   hold back to fix it?

   <details><summary>Answer</summary>

   Chunk boundaries are arbitrary, so the marker can be split across two chunks. Hold back the
   last (longest stop length − 1) characters, 4 for `<END>`, and emit the rest immediately.

   </details>

4. A user closes the browser tab mid-reply. What has to happen for the model server to stop
   generating?

   <details><summary>Answer</summary>

   Your backend must notice the disconnect, stop iterating, and close the stream so the SDK
   closes the HTTP connection to the model server. With async generators, close them
   explicitly (for example with `contextlib.aclosing`). Otherwise the server keeps generating.

   </details>

5. Your test asserts that `llm.stream()` and `llm.chat()` return the same text at temperature 0.
   Why is that test flaky, and what should it check instead?

   <details><summary>Answer</summary>

   Tiny floating-point differences can flip a near-tie between tokens, and one different token
   changes the rest of the reply. Test exact text with `FakeLLM`, and check properties such as
   format, length, or required facts for real models.

   </details>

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
- **Leaving async streams open after `break`.** An async generator is closed later by the event loop, not at the `break`. Use `contextlib.aclosing()` so the HTTP connection closes when you stop.
- **Treating a chunk as a word or a token.** Chunk boundaries are arbitrary. Do any matching (stop sequences, keywords) on a buffer, not on single chunks.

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
