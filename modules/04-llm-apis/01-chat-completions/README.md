# 04.01 — Chat Completions Through One Provider Abstraction
> Prerequisites: [03.08](../../03-language-models/08-how-llms-are-trained/README.md) | Time: 1 h | Requires: local (Ollama); cloud optional
> Library versions: ollama 0.6.4, openai 3.63.0, anthropic 2.17.0, httpx2 2.17.1

## Learning Objectives

You will be able to:

1. Make a chat request to Ollama's REST API by hand and read every field of the response.
2. Explain what differs between the Ollama, OpenAI, and Anthropic chat APIs.
3. Use `common.llm`'s `LLMProvider` Protocol so lesson code never depends on one provider.
4. Switch providers with configuration only.
5. Explain why chat APIs are stateless.

## Connecting to What You Know

An LLM API is a remote procedure: you POST a list of messages and get a message back, plus
token usage. Each provider names things differently, so the course uses the **adapter
pattern**: one interface (`LLMProvider`, a Protocol from 01.04) and one adapter per provider
that translates requests and responses. It's the same move as putting a repository interface in
front of different databases. Tests inject `FakeLLM`, a test double with the same interface
(01.08).

Two more familiar ideas carry over. Choosing the adapter from `GENAI_PROVIDER` is the same as
choosing a database driver from a connection string: configuration picks the implementation,
and the calling code does not change. And the model server behaves like a stateless REST
service: each request must carry everything the server needs, because nothing is kept in a
session between calls.

## The Big Idea (Plain English)

Think of a universal remote control. You own three TVs from three brands, and each brand
listens for different infrared codes. The remote has one set of buttons: power, volume,
play. When you press "play", the remote looks up which code this particular TV expects and
sends that. You learn the buttons once and never think about the codes.

Now map that onto this lesson. The buttons are the four methods every provider offers in
`common.llm`: `chat`, `stream`, `achat`, and `astream`. The brands are Ollama, OpenAI, and
Anthropic. The code table inside the remote is the **adapter**: a small class per provider that
turns "chat with these messages" into the exact request that provider expects, and turns the
provider's reply back into one common shape. Choosing which TV the remote talks to is a setting
(`GENAI_PROVIDER`), not a rewiring job. And for testing, you can point the remote at a fake TV
(`FakeLLM`) that just records which buttons you pressed.

The analogy breaks down in three places. First, a remote only sends; here every request also
comes back with an answer, and the adapter has to translate that answer too. Second, all TVs
show the same film when you press play, but different models give different answers to the
same messages, so the interface is interchangeable while the behavior is not. Third, a
universal remote has no button for a feature only one brand has. The adapter has the same
limit: it exposes what all providers share, and provider-only features need extra work.

## Where You've Seen This

Companies routinely use several model providers: a cheap model for simple tasks, a strong one
for hard tasks, a local one for sensitive data, and a fallback when one provider has an outage
(14.02). An internal abstraction like `common/llm` is how they keep that flexibility. Libraries
like LiteLLM, and agent frameworks (08.06), offer the same idea as a dependency.

## How It Actually Works

### The problem: three APIs that say the same thing differently

Suppose you write a support tool against one provider's SDK. Your code reads the reply from
`choices[0].message.content`, counts cost from `usage.prompt_tokens`, and puts the system
prompt first in the message list. Six months later the company wants a local model for
sensitive tickets and a second cloud provider as a fallback. Now every call site breaks: the
second provider puts the system prompt in a separate parameter, requires `max_tokens`, and
returns a list of content blocks instead of one string. The local server names token counts
`prompt_eval_count` and `eval_count`. None of this is hard, but it is spread across every
file that talks to a model, and your unit tests need a network connection and an API key.

This lesson solves that problem the way you would solve it for databases or payment gateways:
one interface, one adapter per vendor, and a test double. Before looking at the design, it
helps to know what actually happens during one call.

### Intuition, built step by step

**Step 1: it is a remote procedure call.** A **chat completion** is one HTTP request: you send
a list of messages and some options, and you get back one new assistant message plus counts of
how many tokens went in and came out. Nothing else is exchanged.

**Step 2: messages are role-tagged text.** Each message has a **role** (`system`, `user`,
`assistant`, or `tool`) and some content. The role says who wrote it. 04.02 covers roles in
depth.

**Step 3: the model never sees a list.** A language model (Module 03) reads one sequence of
tokens and predicts the next one. So the server must flatten your list into one string. It does
this with the model's **chat template**: a formatting rule, learned during fine-tuning (03.08),
that wraps each message in special marker tokens (03.06). The flattened string ends with the
marker that opens an assistant turn, so the most likely continuation is the assistant's reply.

**Step 4: the server runs the model in two phases.** First, **prefill**: the model processes all
prompt tokens in one pass and stores intermediate results in the **KV cache** (03.06), a
per-request memory of the prompt that later steps reuse. Second, **decode**: the model produces
one token per step, appending each to the sequence, until it emits an end-of-turn token or hits
the token limit. Prefill handles many tokens at once, so it is fast per token. Decode is
sequential, so it usually dominates the wait for long replies.

**Step 5: counting is a by-product.** The server knows exactly how many tokens it prefilled and
how many it generated, because it tokenized the prompt and ran the decode loop itself. Those two
numbers are the **usage** counts, and they are what cloud providers bill on.

**Step 6: the reply is translated back.** The server turns the generated tokens back into text
and returns JSON. The adapter in `common/llm` reads the provider-specific fields and builds a
`ChatResponse`.

### Precise definition

In `common/llm/base.py` the contract is:

- **`Message`**: a Pydantic model with `role` (one of `"system"`, `"user"`, `"assistant"`,
  `"tool"`), `content` (a string), and optional `tool_calls`, `tool_call_id`, and `name` for
  Module 07.
- **`LLMProvider`**: a **Protocol**, a structural interface (01.04). Any object with the
  attributes `name` and `model` and the methods `chat`, `stream`, `achat`, and `astream` with
  these keyword options satisfies it, with no inheritance needed:
  - `tools`: tools the model may call (Module 07).
  - `temperature`: sampling temperature (03.07); `None` means the provider's default.
  - `max_tokens`: a cap on generated tokens; `None` means the provider's default.
  - `json_mode`: ask for a single JSON object (04.04).
- **`ChatResponse`**: `content` (string), `tool_calls`, `usage`, `model` (the model name the
  provider reported), and `latency_ms` (wall-clock milliseconds measured by the adapter around
  the SDK call, so it includes network time and model loading).
- **`Usage`**: `input_tokens`, `output_tokens`, and a computed `total_tokens` equal to their sum.

`get_provider()` in `common/llm/factory.py` reads `GENAI_PROVIDER` (default `ollama`) and
returns the matching adapter. It imports each SDK only inside its branch, so a learner without
the cloud SDKs installed can still run everything locally.

### Worked example: one call, end to end

Trace step 2 of `main.py`: `llm.chat([Message.user(QUESTION)], temperature=0)` with the Ollama
provider and the CI model `qwen2.5:1.5b`.

```mermaid
sequenceDiagram
    participant L as lesson code
    participant A as OllamaProvider
    participant S as Ollama server
    participant M as model
    L->>A: chat([Message.user(...)], temperature=0)
    A->>A: _kwargs() builds model, messages, options
    A->>S: POST /api/chat (JSON)
    S->>S: load model if needed, apply chat template, tokenize
    S->>M: prefill 49 prompt tokens
    M-->>S: logits for the first new token
    loop decode, one token per step
        S->>M: last token + KV cache
        M-->>S: next token
    end
    S-->>A: JSON with message, prompt_eval_count, eval_count, durations
    A->>A: from_ollama_response() builds ChatResponse
    A-->>L: ChatResponse(content, usage, model, latency_ms)
```

*What to notice:* the lesson code touches only the first and last arrows; everything in
between is the adapter's and the server's job.

1. **Build the request.** `OllamaProvider._kwargs()` produces
   `{"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "A customer's tent pole snapped..."}], "options": {"temperature": 0}}`.
   Temperature goes inside `options` because that is where Ollama expects sampling settings.
2. **Send it.** The `ollama` SDK POSTs this to `http://localhost:11434/api/chat` with streaming
   off, the same request `raw_ollama_chat()` builds by hand in step 1.
3. **Load the model.** If the model is not in memory, the server loads it first. The response
   field `load_duration` reports this time. This is why step 1 took 2.39 s of server time and
   step 2, with the model already loaded, took 653 ms end to end.
4. **Apply the template and tokenize.** The question is 94 characters. By the four-characters-
   per-token rule of thumb (03.01) that is about 24 tokens, yet the server reported
   `prompt_eval_count` = 49. The difference is the template: role markers, special tokens, and
   any default text the model's template inserts. You pay for those tokens on every call.
5. **Prefill.** The model processes the 49 tokens in one pass. `prompt_eval_duration` reports
   how long that took.
6. **Decode.** At temperature 0 the server picks the most likely token at each step (greedy
   decoding, 03.07). It ran 22 steps in step 2 (23 in step 1) and stopped at the end-of-turn
   token. `eval_count` is the number of generated tokens and `eval_duration` is the decode time.
   `done_reason` says why it stopped (for example `stop` for a natural end, or `length` when it
   hit the token cap).
7. **Translate back.** `from_ollama_response()` reads `message.content`, maps
   `prompt_eval_count` to `input_tokens` and `eval_count` to `output_tokens`, and returns a
   `ChatResponse` with `usage=Usage(input_tokens=49, output_tokens=22)` and a `latency_ms` of
   about 653. `usage.total_tokens` is 49 + 22 = 71.

Two details in the Run It output are worth reading closely. Steps 1 and 2 sent identical
requests at temperature 0 and still got slightly different wording ("or provide a repair
service" versus "or a repair service") and different output counts (23 versus 22). 03.07
explains why identical requests can diverge. Also, `total_duration` is in nanoseconds:
2,390,000,000 ns is 2.39 s.

### The same messages in three formats

Here is one conversation, `[Message.system("Be brief."), Message.user("Hi")]`, called with
`temperature=0, max_tokens=100`, as each adapter's `_kwargs()` builds it (model names are the
course defaults from `common/config.py`):

| | Ollama (`OllamaProvider`) | OpenAI (`OpenAIProvider`) | Anthropic (`AnthropicProvider`) |
|---|---|---|---|
| model | `"qwen2.5:3b"` | `"gpt-4o-mini"` | `"claude-haiku-4-5"` |
| system prompt | `{"role": "system", "content": "Be brief."}` in `messages` | same, in `messages` | removed from `messages`; sent as `system="Be brief."` |
| messages | `[{system...}, {"role": "user", "content": "Hi"}]` | `[{system...}, {"role": "user", "content": "Hi"}]` | `[{"role": "user", "content": "Hi"}]` |
| temperature | `options={"temperature": 0, ...}` | `temperature=0` | `temperature=0` |
| token cap | `options={..., "num_predict": 100}` | `max_completion_tokens=100` | `max_tokens=100` (1024 if you pass none, because the API requires it) |
| `json_mode=True` | `format="json"` | `response_format={"type": "json_object"}` | no flag; appends "Respond with a single valid JSON object and nothing else." to `system` |
| reply text | `message.content` | `choices[0].message.content` | text blocks in `content`, joined |
| usage | `prompt_eval_count`, `eval_count` | `usage.prompt_tokens`, `usage.completion_tokens` | `usage.input_tokens`, `usage.output_tokens` |
| tool-call ids | none; the adapter generates `call_xxxxxxxx` | provided | provided |

Every row is a small decision that would otherwise live in your business code. If you send two
system messages, Ollama and OpenAI receive both in order, and the Anthropic adapter joins them
with a blank line into one `system` string.

### The design: Protocol plus adapters

```mermaid
classDiagram
    class LLMProvider {
        <<Protocol>>
        name: str
        model: str
        chat(messages) ChatResponse
        stream(messages) Iterator
        achat(messages) ChatResponse
        astream(messages) AsyncIterator
    }
    class OllamaProvider
    class OpenAIProvider
    class AnthropicProvider
    class FakeLLM
    LLMProvider <|.. OllamaProvider : satisfies
    LLMProvider <|.. OpenAIProvider : satisfies
    LLMProvider <|.. AnthropicProvider : satisfies
    LLMProvider <|.. FakeLLM : satisfies
```

*What to notice:* the dotted arrows mean "has the right shape", not "inherits from"; none of
the four classes imports or subclasses `LLMProvider`.

Each adapter has the same three parts: a `to_<provider>_messages()` function (request
translation), a `from_<provider>_response()` function (response translation), and a
`_translate_error()` method (error translation). The translation functions are module-level
and pure, so they can be unit-tested without a network. The constructors also accept
`client=` and `async_client=`, which is constructor-based dependency injection: tests pass a
stub SDK client and check the exact request.

**Why a Protocol and not an abstract base class?** A Protocol checks shape, not ancestry.
`FakeLLM`, the exercise's `CannedProvider`, and the `CountingProvider` wrapper in 04.04 all
work without inheriting from anything in `base.py`. Because `LLMProvider` is marked
`@runtime_checkable`, `isinstance(obj, LLMProvider)` works at runtime. That check only confirms
the attributes and methods exist; it does not check their signatures. The type checker (mypy in
CI) does check signatures.

### Statelessness

The server keeps nothing between calls that you can rely on. The KV cache from step 4 belongs
to one request; a server may keep it briefly as a speed-up (04.06), but never as memory of the
conversation. In Run It step 4, call 2 answered "unknown" because its request contained only
its own message. This is a deliberate design: any server replica can handle any request, with
no session affinity, which is how a provider serves many users. The cost moves to you. Your
code stores the history and resends it every turn, and you pay for those input tokens each time
(04.02, 04.07).

### Why it is designed this way

- **Alternative 1: call one SDK directly everywhere.** Fastest to start. It couples every call
  site to one vendor's field names and makes tests depend on the network. It loses as soon as
  you need a second provider or offline tests.
- **Alternative 2: use one wire format everywhere.** Many servers, Ollama included, offer an
  OpenAI-compatible endpoint, so one SDK could talk to several backends. This works well in
  practice, but compatibility is partial (system-prompt handling, JSON mode, and tool calling
  differ at the edges) and you still need a fake for tests.
- **Alternative 3: depend on a multi-provider library** such as LiteLLM or an agent framework
  (08.06). This gives broad coverage for little code. It adds a large dependency whose
  translations you cannot read in one sitting, which works against this course's goal of
  understanding what the framework hides.
- **Chosen: a thin, owned abstraction.** About 150 lines per provider that you can read end to
  end. The cost is that you maintain it when providers change their APIs, and you only get
  features all providers share.

### Errors: what can go wrong and what to do

| Failure | Typical HTTP status | What this code does | What you should do |
|---|---|---|---|
| server not reachable | none (connection refused) | Ollama and cloud adapters raise `SetupError` ("not reachable") | start Ollama or check the network; do not retry in a tight loop |
| bad or missing API key | 401 | cloud adapters raise `SetupError` ("rejected the API key"); a missing key fails in the constructor | fix `.env`; never retry |
| unknown model | 404 | Ollama adapter raises `SetupError` with `ollama pull <model>`; cloud SDK errors pass through | fix the model name or pull it; never retry |
| invalid request (bad parameter, prompt too long) | 400 | SDK error passes through | fix the request; retrying the same request fails the same way |
| rate limited | 429 | SDK error passes through | wait and retry with backoff; honor a `Retry-After` header if present |
| provider error or overload | 5xx | SDK error passes through | retry with backoff, bounded; fall back to another provider (14.02) |
| slow response | none (client timeout) | the SDK raises after `GENAI_REQUEST_TIMEOUT_S` (default 120 s) | retry once, or stream long replies (04.03) |

The rule behind the table: retry only when the same request could succeed later (429, 5xx,
timeouts, dropped connections). Everything else is a bug or a configuration problem, and
retrying just repeats the failure. `SetupError` is reserved for problems in the learner's
environment that have one known fix; `run_main()` prints that fix instead of a stack trace.
Runtime conditions such as 429 stay as exceptions so the caller can decide. The official cloud
SDKs also retry some of these errors a few times on their own by default; check your SDK
version's documentation before adding a second retry layer on top.

**Worked backoff schedule.** With **exponential backoff** you wait a base delay, then double it
after each failure. With a 1 s base and 4 retries, the waits are 1, 2, 4, and 8 s, for a worst
case of 15 s before you give up. **Jitter** randomizes each wait (for example, uniformly between
0 and the computed delay) so that many clients that failed together do not retry together; with
that "full jitter" scheme the expected total wait is half the worst case, 7.5 s. 04.06 builds
this.

### Variants and related ideas

- **Async methods** (`achat`, `astream`) run many requests concurrently on one thread (01.07);
  04.03 uses them.
- **Streaming** (`stream`) returns text as it is generated instead of one final message (04.03).
- **Structured output** (`json_mode`, `generate_structured`) asks for machine-readable replies
  (04.04).
- **Tool calling** uses the `tools` option and `ToolCall` objects (Module 07).
- **Stateful "responses" APIs** keep conversation state on the provider's side. They trade the
  statelessness above for convenience and tighter vendor coupling.

### Failure modes and limits

- **Lowest common denominator.** Features one provider has and others lack (special caching
  controls, built-in tools) are not in the Protocol. Add them deliberately, or call the SDK
  directly in the one place that needs them.
- **Silent truncation.** `ChatResponse` carries no stop reason. If a reply hits `max_tokens`, it
  just ends mid-sentence. When length matters, compare `usage.output_tokens` with your cap.
- **Counts differ by provider.** Token counts come from each provider's own tokenizer and
  template, so the same text gives different counts on different providers.
- **Latency includes setup.** `latency_ms` wraps the whole SDK call, so model loading and network
  time are inside it. Measure after a warm-up call.
- **Behavior is not portable.** The adapter makes the *call* portable. Prompts tuned on one model
  need re-measuring on another (04.05).

### Check your understanding

1. Step 1 reported 2.39 s of server time and step 2 reported 653 ms for the same prompt. Which
   response field would confirm the reason?

   <details><summary>Answer</summary>

   `load_duration`. The first request after the server starts loads the model into memory, and
   that time is part of `total_duration`. Step 2 found the model already loaded.

   </details>

2. The question is about 24 tokens by the four-characters-per-token rule, but
   `prompt_eval_count` was 49. Where did the other tokens come from?

   <details><summary>Answer</summary>

   From the chat template. The server wraps each message in role markers and special tokens,
   and some templates add default text. All of it is prefilled and counted as input.

   </details>

3. You call `chat([Message.system("A"), Message.system("B"), Message.user("Hi")])`. What does
   each adapter send?

   <details><summary>Answer</summary>

   Ollama and OpenAI send all three messages in order, with both system messages in the list.
   The Anthropic adapter removes both from the list and sends `system="A\n\nB"` with a single
   user message.

   </details>

4. A batch job gets a 429 on one request and a 401 on another. Which should it retry?

   <details><summary>Answer</summary>

   Only the 429, after a backoff delay. A 401 means the key is wrong; every retry will fail the
   same way, so fix the configuration instead.

   </details>

5. `FakeLLM` never mentions `LLMProvider` in its class definition. Why does
   `isinstance(FakeLLM(), LLMProvider)` return `True`, and what does that check not verify?

   <details><summary>Answer</summary>

   `LLMProvider` is a `runtime_checkable` Protocol, so `isinstance` checks only that the object
   has the required attributes and methods. It does not check parameter names or types; mypy
   does that statically.

   </details>

## Code Walkthrough

- `raw_ollama_chat()` builds the JSON body by hand and posts it with httpx2 (01.09), turning connection errors and 404s (model not pulled) into `SetupError` with a fix.
- `get_provider()` returns the configured adapter, and `llm.chat([Message.user(...)], temperature=0)` returns a `ChatResponse` with `content`, `usage`, `model`, and `latency_ms`.
- `common/llm/ollama_provider.py`, `openai_provider.py`, and `anthropic_provider.py` are each about 150 lines and worth reading: they're the whole translation layer.
- `main(provider=...)` lets tests pass `FakeLLM`. The raw-HTTP step is skipped then.

## Run It

```bash
uv run python modules/04-llm-apis/01-chat-completions/main.py
GENAI_PROVIDER=openai uv run python modules/04-llm-apis/01-chat-completions/main.py   # needs OPENAI_API_KEY
```

Output (captured in CI with `GENAI_OLLAMA_MODEL=qwen2.5:1.5b` on a 4-core CPU; the course default is the larger `qwen2.5:3b`):

```text
[Step 1] The raw HTTP call (Ollama /api/chat)
------------------------------------------------------------------------
  request                      POST http://localhost:11434/api/chat  model=qwen2.5:1.5b
  response keys                ['created_at', 'done', 'done_reason', 'eval_count', 'eval_duration', 'load_duration', 'message', 'model', 'prompt_eval_cached_count', 'prompt_eval_count', 'prompt_eval_duration', 'total_duration']
  message.content              A support should offer a replacement tent pole or provide a repair service to ensure the customer's safety and comfort.
  tokens in / out              49 / 23
  server time                  2.39 s

[Step 2] The same request through the LLMProvider Protocol
------------------------------------------------------------------------
  provider / model             ollama / qwen2.5:1.5b
  reply                        A support should offer a replacement tent pole or a repair service to ensure the customer's safety and comfort.
  usage                        input_tokens=49 output_tokens=22
  latency                      653 ms

[Step 4] Requests are stateless: the model remembers nothing between calls
------------------------------------------------------------------------
  call 1 reply                 Noted.
  call 2 reply                 unknown
  The second call never saw the first. 04.02 sends the history explicitly.
```

Step 1 took 2.39 s and step 2 took 0.65 s for the same prompt: the first call loaded the model
into memory. Expect a slow first request after Ollama starts.

## Experiment

1. Set `GENAI_PROVIDER=fake` and run. What does `FakeLLM` reply, and why is that useful in tests?
2. Call `raw_ollama_chat` with `"stream": true` (and `stream=True` in httpx2). What does the response body look like?
3. If you have an API key, run with `GENAI_PROVIDER=anthropic` and compare latency and wording.
4. Read `to_anthropic_messages` in `common/llm/anthropic_provider.py`. What happens to two system messages?

## Exercises

Open `exercises.py`.

1. **Easy:** `to_ollama_payload(messages, model, temperature)`.
2. **Medium:** `from_ollama_json(body)` → `ChatResponse`.
3. **Hard:** `CannedProvider`: a complete `LLMProvider` (chat, stream, achat, astream) without inheritance. The test checks `isinstance(..., LLMProvider)`.

```bash
uv run pytest modules/04-llm-apis/01-chat-completions --target=exercises
```

## Common Pitfalls

- **Provider SDK types leaking into business code.** Keep them in the adapter, so switching providers stays a one-line change.
- **Missing `max_tokens` on Anthropic.** It's required; the adapter defaults it to 1024.
- **Keys in code.** Use `.env`. `common.config` reads keys as `SecretStr`, so they never print.
- **Judging latency by the first call.** Local models load on first use, and cloud APIs have cold paths too.
- **Retrying errors that cannot succeed.** A 401, a 404, or a 400 fails the same way every time. Retry only 429s, 5xx errors, and timeouts, with backoff and a limit.
- **Comparing token counts across providers.** Each provider has its own tokenizer and chat template, so the same messages produce different `input_tokens`.
- **Missing truncated replies.** A reply that hit `max_tokens` simply stops. If `usage.output_tokens` equals your cap, the reply was probably cut off.

## Industry Reality Check

- **Established:** chat-message APIs (role + content), token usage reporting, and a thin internal abstraction over several providers.
- **Emerging:** OpenAI-compatible endpoints as a de facto standard (Ollama and many hosts offer one), and provider "responses" APIs with built-in tools and state.
- **Likely hype:** "models are interchangeable." The interface is; the behavior isn't. Prompts tuned for one model often need re-measuring on another (04.05).

## Key Takeaways

- A chat completion is: POST messages, get one assistant message and token usage back.
- Providers differ in parameter names, system prompt placement, and response shape; an adapter per provider hides that.
- `get_provider()` plus `GENAI_PROVIDER` lets one codebase run on Ollama, OpenAI, Anthropic, or a fake.
- Requests are stateless, so your code owns the conversation.
- Expect a slow first call while a local model loads.

## Go Deeper

- 🛠 **Ollama API reference**, Ollama (Beginner). Every endpoint and field used in this lesson. [github.com](https://github.com/ollama/ollama/blob/main/docs/api.md)
- 🛠 **OpenAI API reference: Chat Completions**, OpenAI (Intermediate). Request and response fields for the OpenAI adapter. [platform.openai.com](https://platform.openai.com/docs/api-reference/chat)
- 🛠 **Anthropic Messages API**, Anthropic (Intermediate). How system prompts, content blocks, and max_tokens work. [docs.anthropic.com](https://docs.anthropic.com/en/api/messages)

## Next

[04.02 — System Prompts, Roles, and Conversation State](../02-system-prompts-and-conversations/README.md)
