# 04.06 — Cost, Latency, Rate Limits, Retries, and Caching
> Prerequisites: [04.05](../05-prompt-engineering/README.md) | Time: 1 h | Requires: local (Ollama)
> Library versions: tenacity 9.2.1, ollama 0.6.4

## Learning Objectives

You will be able to:

1. Measure LLM latency as percentiles, and token usage per request.
2. Turn token usage into per-request and monthly cost estimates.
3. Retry rate-limited calls with bounded, jittered exponential backoff using tenacity.
4. Cache identical requests safely, with a key that covers everything that changes the answer.
5. Say when caching LLM responses is wrong.

## Connecting to What You Know

An LLM provider is a metered, rate-limited, high-latency dependency. Everything you know about
calling such services applies: watch p95 latency and not the average, budget by unit cost,
retry 429/5xx with exponential backoff and jitter (01.03), and cache idempotent requests. The
new parts are that the unit is the **token** and that latency grows with output length.

## The Big Idea (Plain English)

Each model call is like a taxi ride: you pay by distance (tokens), the trip time varies
(latency), and at rush hour the dispatcher says "try again in a minute" (rate limit). If you
ask the same question twice, it's cheaper to write down the first answer than to take the same
ride again (cache).

## Where You've Seen This

Teams estimate a feature's cost before launch ("summarize every ticket: what does that cost per
month?"), set latency budgets for chat, and protect themselves from provider rate limits.
Caching is common for repeated questions (FAQ bots, embedding the same documents) and for
re-running test suites against real models.

## How It Actually Works

### Latency: measure the distribution

Over 8 identical requests: p50 1,312 ms, p95 2,004 ms, mean 1,402 ms, standard deviation
228 ms. Users feel the tail, so report p95/p99, not just the mean. Latency ≈ time to process
the prompt + (output tokens × time per output token). Shorter outputs are the most reliable
way to cut latency (04.05's strict format cut it four-fold).

### Cost: tokens × price

cost = input_tokens × price_in + output_tokens × price_out (per million tokens)

At 65 tokens in and 44 out, 10,000 tickets a day for a month cost:

| price point (illustrative) | per 1M in / out | per month |
|---|---|---|
| small hosted model | $0.15 / $0.60 | $10.94 |
| mid-size hosted model | $1.00 / $4.00 | $72.90 |
| large hosted model | $5.00 / $20.00 | $364.50 |
| local (Ollama) | $0 / $0 | hardware, power, operations |

Output tokens usually cost 3–5× input tokens. Long system prompts and RAG context (Module 06)
multiply the input side on every call. Check your provider's current price page; the numbers
above only illustrate the arithmetic.

### Retries

```mermaid
flowchart LR
    C[call] --> R{error?}
    R -->|no| OK[return]
    R -->|429 / 5xx / timeout| W["wait random(0, base x 2^n), capped"]
    W -->|"attempt < max"| C
    R -->|"400 / auth / validation"| F[fail now]
    W -->|attempts exhausted| F
```

*What to notice:* only transient errors are retried, the number of attempts is bounded, and
the waits are randomized ("jitter") so many clients don't retry in lockstep.

`tenacity.Retrying(retry=retry_if_exception_type(RateLimitError), wait=wait_random_exponential(multiplier=0.1, max=2), stop=stop_after_attempt(5))`
is the production version of 01.03's hand-written decorator. Respect a `Retry-After` header
when the provider sends one.

### Caching

Key = SHA-256 of (model, messages, parameters), serialized with sorted keys. Same key → same
stored reply. Here the second identical request took 0.3 ms instead of 391 ms.

Cache only when the same input should give the same output: temperature 0, no time-dependent
context, no per-user data you mustn't share across users. Include *everything* that changes the
answer in the key (model version, system prompt, parameters), or you'll serve stale answers
after a prompt change. Semantic caching (matching *similar* questions) comes in 14.02.

## Code Walkthrough

- `percentile()` is a nearest-rank percentile, enough for dashboards. Exercise 2 implements it exactly.
- `FlakyProvider` raises `RateLimitError` for the first two calls, standing in for HTTP 429.
- `before_sleep` records each wait tenacity chose. The waits are tiny because `multiplier=0.1`; production values are seconds.
- `DiskCache.key()` uses `json.dumps(..., sort_keys=True)` so equal requests always serialize identically, then hashes.

## Run It

```bash
uv run python modules/04-llm-apis/06-cost-latency-retries-caching/main.py
```

Output (captured in CI with `qwen2.5:1.5b`):

```text
[Step 1] Latency and tokens over 8 identical requests
------------------------------------------------------------------------
  p50 / p95 / max (ms)         1312 / 2004 / 2004
  mean / stdev (ms)            1402 / 228
  tokens in / out per request  65 / 44

[Step 2] Cost at 10,000 tickets per day
------------------------------------------------------------------------
  price point            per 1M in / out  per 1k requests  per month
  ---------------------  ---------------  ---------------  ---------
  small hosted model     $0.15 / $0.60    $0.0364          $10.94
  mid-size hosted model  $1.00 / $4.00    $0.2430          $72.90
  large hosted model     $5.00 / $20.00   $1.2150          $364.50
  local (Ollama)         $0.00 / $0.00    $0.0000          $0.00

[Step 3] Retry a rate-limited call: exponential backoff with jitter
------------------------------------------------------------------------
  attempts                     3
  waits before retries (s)     [0.005, 0.003]
  final reply received         True

[Step 4] Cache identical requests
------------------------------------------------------------------------
  call 1                       MISS 391.4 ms  'Provides support and shape.'
  call 2                       HIT  0.3 ms  'Provides support and shape.'
```

## Experiment

1. Double `max_tokens` and ask for a longer answer. How do p50 latency and cost change?
2. Change `retry_if_exception_type(RateLimitError)` to retry on `Exception`, and make the flaky provider raise `ValueError`. Why is that bad?
3. Change the system prompt in `REQUEST` by one character. Does the cache still hit?
4. Add your provider's real prices to `PRICES` and estimate a feature you're planning.

## Exercises

Open `exercises.py`.

1. **Easy:** `request_cost(...)`, including provider prompt-caching discounts.
2. **Medium:** `nearest_rank_percentile(values, p)`.
3. **Hard:** `full_jitter_delays(attempts, base, cap, rng)`.

```bash
uv run pytest modules/04-llm-apis/06-cost-latency-retries-caching --target=exercises
```

## Common Pitfalls

- **Averages instead of percentiles.** One slow call in twenty is invisible in the mean and very visible to users.
- **Forgetting output tokens cost more.** Verbose prompts that produce verbose answers are expensive twice.
- **Retrying non-transient errors**, or retrying without a bound.
- **Cache keys that miss inputs.** A cache that ignores the system prompt or model version serves wrong answers after a change.
- **Caching sampled (temperature > 0) or user-specific responses** and showing them to other users.

## Industry Reality Check

- **Established:** token-based cost models, p95 latency budgets, tenacity-style backoff, and exact-match caching.
- **Emerging:** provider-side prompt caching (discounted repeated prefixes), batch APIs at lower prices for non-urgent work, and semantic caches.
- **Likely hype:** "LLM costs will soon be negligible." Prices per token keep falling, but usage grows faster (longer contexts, agents making many calls). Budgeting still matters (14.03).

## Key Takeaways

- Measure p50 and p95 latency; latency grows with output length.
- Cost = tokens in × price in + tokens out × price out, multiplied by volume.
- Retry only transient errors, with bounded attempts and jittered exponential backoff.
- Cache deterministic requests, with a key that covers model, messages, and parameters.
- Local models have no per-token price but do have real costs.

## Go Deeper

- 🛠 **tenacity documentation** (Intermediate). Retry strategies, stop conditions, and callbacks. [tenacity.readthedocs.io](https://tenacity.readthedocs.io/en/latest/)
- 📄 **Exponential Backoff And Jitter**, Marc Brooker, AWS Architecture Blog (Intermediate). Why full jitter beats plain exponential backoff. [aws.amazon.com](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)
- 🛠 **Rate limits**, OpenAI documentation (Beginner). How requests-per-minute and tokens-per-minute limits work. [platform.openai.com](https://platform.openai.com/docs/guides/rate-limits)

## Next

[04.07 — Context Windows and Context Management](../07-context-windows/README.md)
