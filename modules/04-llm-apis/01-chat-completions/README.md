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

## The Big Idea (Plain English)

Ordering through a universal remote: you press "play" and the remote sends whatever signal
this particular TV brand understands. Lessons press "chat"; the adapter speaks Ollama, OpenAI,
or Anthropic.

## Where You've Seen This

Companies routinely use several model providers: a cheap model for simple tasks, a strong one
for hard tasks, a local one for sensitive data, and a fallback when one provider has an outage
(14.02). An internal abstraction like `common/llm` is how they keep that flexibility. Libraries
like LiteLLM, and agent frameworks (08.06), offer the same idea as a dependency.

## How It Actually Works

### The wire format

```text
POST http://localhost:11434/api/chat
{"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "..."}],
 "stream": false, "options": {"temperature": 0}}

200 OK
{"model": "...", "message": {"role": "assistant", "content": "..."},
 "prompt_eval_count": 49, "eval_count": 23, "total_duration": 2390000000, ...}
```

`prompt_eval_count` and `eval_count` are input and output tokens (03.01), and
`total_duration` is in nanoseconds.

### Three providers, one interface

| | Ollama | OpenAI (Chat Completions) | Anthropic (Messages) |
|---|---|---|---|
| system prompt | a message with role `system` | a message with role `system` | separate `system=` parameter |
| required params | model, messages | model, messages | model, messages, **max_tokens** |
| reply text | `message.content` | `choices[0].message.content` | `content[0].text` (list of blocks) |
| usage | `prompt_eval_count`, `eval_count` | `usage.prompt_tokens`, `completion_tokens` | `usage.input_tokens`, `output_tokens` |
| auth | none (local) | `OPENAI_API_KEY` | `ANTHROPIC_API_KEY` |

```mermaid
flowchart LR
    L[lesson code] --> P[["LLMProvider Protocol<br/>chat, stream, achat, astream"]]
    P --> O[OllamaProvider] --> OA[(Ollama :11434)]
    P --> OP[OpenAIProvider] --> OAPI[(OpenAI API)]
    P --> AP[AnthropicProvider] --> AAPI[(Anthropic API)]
    P --> F[FakeLLM] --> T[tests]
```

*What to notice:* lesson code depends on the Protocol only, and `get_provider()` reads
`GENAI_PROVIDER` from the environment or `.env` to choose an adapter.

**Version note:** OpenAI's newer Responses API is also available. The course uses Chat
Completions because its message format matches the other providers most closely; the adapter
keeps that choice in one file.

### Stateless requests

The model keeps no memory between calls. In step 4, call 2 answered "unknown" to "what is my
order number?" because it never saw call 1. Conversation memory is the history your code
resends (04.02).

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
