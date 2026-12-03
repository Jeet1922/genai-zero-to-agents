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

Two more familiar ideas map directly:

- **Capacity planning for a database.** You estimate queries per second and cost per query
  before launch. Here you estimate requests per day, tokens per request, and price per token.
- **Memoization.** A response cache is memoization of a slow, expensive function. It is only
  correct when the function is pure: same inputs, same output, no side effects. An LLM call is
  pure only under conditions this lesson spells out.

## The Big Idea (Plain English)

Think of each model call as a taxi ride across town. You pay by distance, and the meter runs
on two rates: a cheaper rate for the distance to pick you up (the tokens you send) and a pricier
rate for the ride itself (the tokens the model writes). Longer rides cost more, and they take
longer, mostly because of the part where the car is actually moving.

The trip time varies. Most rides take about the same time, but now and then you hit traffic,
and the rides you remember are the slow ones. So a taxi company that wants happy customers
tracks "95 rides in 100 arrive within X minutes", not the average. At rush hour the dispatcher
says "no cars, try again in a minute" (a rate limit). If every caller redials at exactly the
same moment, the line jams again, so sensible callers wait a random amount of time before they
try again, and they give up after a few tries.

Finally, if a hundred people ask for the same ride from the same place to the same place, the
company could write down the route once and hand it out (a cache). That works only if the
answer really is the same for everyone: same start, same destination, same rules, nothing
personal in it.

Where the analogy breaks down: a taxi's cost per kilometer is fixed, but a model's latency per
output token depends on the hardware, the model size, and how busy the server is. There is
also no taxi equivalent of the model's uneven handling of input: reading a long prompt is fast
per token, but it still makes every later output token a little more expensive to compute.
And a written-down route is exactly right every time, while a cached model answer is only
right if nothing that affects the answer has changed since you stored it.

## Where You've Seen This

Teams estimate a feature's cost before launch ("summarize every ticket: what does that cost per
month?"), set latency budgets for chat, and protect themselves from provider rate limits.
Caching is common for repeated questions (FAQ bots, embedding the same documents) and for
re-running test suites against real models.

## How It Actually Works

### The problem

A team ships "summarize every support ticket" with one test call that took about a second and
cost a fraction of a cent. In production three things go wrong. Users complain that some
summaries take several seconds, although the dashboard shows a healthy average. The month's bill
is several times the estimate, because the system prompt grew and a retry loop retried failed
requests without limit. And during a traffic spike the provider starts returning HTTP 429
("too many requests"), every worker retries immediately, and the spike gets worse. None of these
are model problems. They are the normal problems of a metered, rate-limited remote dependency,
with tokens as the unit.

### Latency anatomy

The time from "send request" to "last token received" has four parts:

1. **Network**: round trips between your service and the provider. Tens of milliseconds for a
   hosted API, close to zero for a local Ollama server.
2. **Queueing**: time waiting for a free model server. Near zero when quiet, large under load.
   You cannot control it, but it is where most tail latency on hosted APIs comes from.
3. **Prefill**: the model processes all input tokens in one parallel pass and produces the
   first output token (04.03 calls the time until then TTFT). Cost grows with input length,
   but the work is parallel, so it is fast per token.
4. **Decode**: the model generates output tokens one at a time, one forward pass each (03.06).
   This is sequential, so it is slow per token.

```text
latency ≈ network + queueing + input_tokens × t_prefill + output_tokens × t_decode
```

- `t_prefill` is seconds per input token during prefill; `t_decode` is seconds per output token.
- `t_decode` is typically many times larger than `t_prefill`, which is why output length
  dominates.

```mermaid
sequenceDiagram
    participant App
    participant Provider
    App->>Provider: request (65 input tokens)
    Note over Provider: queueing (0 to many ms)
    Note over Provider: prefill: all 65 tokens in one pass
    Provider-->>App: first token (TTFT)
    Note over Provider: decode: 1 forward pass per token
    Provider-->>App: last token
```

*What to notice:* prefill is one parallel step; decode is a loop, so its time scales with the
number of output tokens.

**Worked estimate (illustrative rates).** Take the request in `main.py`: 65 input tokens and
about 44 output tokens. Assume 50 ms of network and queueing, a prefill speed of 1,000 tokens
per second, and a decode speed of 25 ms per token. These rates are illustrative, not measured.

| part | arithmetic | ms |
|---|---|---|
| network + queueing | assumed | 50 |
| prefill | 65 tokens ÷ 1,000 tokens/s | 65 |
| decode | 44 tokens × 25 ms | 1,100 |
| total | 50 + 65 + 1,100 | 1,215 |

Decode is 1,100 of 1,215 ms, about 90%. The measured p50 in Run It was 1,312 ms, the same
order of magnitude. The practical lesson: halving output tokens roughly halves latency, while
halving input tokens barely moves it. That is why 04.05's strict output format cut latency
four-fold.

### Latency: measure the distribution

Over 8 identical requests: p50 1,312 ms, p95 2,004 ms, mean 1,402 ms, standard deviation
228 ms. Users feel the tail, so report p95/p99, not just the mean.

A **percentile** p is the value below which p% of observations fall. **p50** (the median) is a
typical request; **p95** is the latency that 1 request in 20 exceeds. The **nearest-rank**
definition is the simplest exact one:

```text
rank = ceil(p / 100 × n)        (1-based; p = 0 gives the minimum)
pXX  = sorted_values[rank]
```

- `n` is the number of measurements; `ceil` rounds up to the next whole number.
- The formula picks an actual observed value, never an interpolated one.

**Worked example (illustrative latencies).** Ten requests took, in ms:
910, 1240, 1080, 1350, 990, 4200, 1150, 1310, 1020, 1630.

Sorted: 910, 990, 1020, 1080, 1150, 1240, 1310, 1350, 1630, 4200.

| statistic | arithmetic | value (ms) |
|---|---|---|
| mean | 14,880 ÷ 10 | 1,488 |
| p50 | rank = ceil(0.50 × 10) = 5 → 5th value | 1,150 |
| p90 | rank = ceil(0.90 × 10) = 9 → 9th value | 1,630 |
| p95 | rank = ceil(0.95 × 10) = ceil(9.5) = 10 → 10th value | 4,200 |
| p99 | rank = ceil(0.99 × 10) = ceil(9.9) = 10 → 10th value | 4,200 |

One slow request (4,200 ms) pulls the mean above 8 of the 10 values, so the mean describes no
real user. The p50 says "typical is about 1.15 s"; the p95 says "1 in 20 waits over 4 s".
With only 10 samples, p95 and p99 are both just the maximum. Tail percentiles need many samples
(hundreds for p99) to mean anything.

### Cost: tokens × price

```text
cost = input_tokens × price_in / 1,000,000 + output_tokens × price_out / 1,000,000
```

- `input_tokens`, `output_tokens`: counts from the response's usage field.
- `price_in`, `price_out`: dollars per million tokens, set by the provider and model.
- Dividing by 1,000,000 converts "per million tokens" into "per token".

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

**Worked example: one request, then a month.** The printed "65 / 44" are averages rounded to
whole tokens; `main.py` computes the table from the unrounded averages. The table's figures
are consistent with an average of 44.5 output tokens (Python formats 44.5 as `44`, because it
rounds halves to even). Using the mid-size price point:

| step | arithmetic | result |
|---|---|---|
| input cost | 65 × $1.00 ÷ 1,000,000 | $0.000065 |
| output cost | 44.5 × $4.00 ÷ 1,000,000 | $0.000178 |
| per request | 0.000065 + 0.000178 | $0.000243 |
| per 1,000 requests | 0.000243 × 1,000 | $0.2430 |
| requests per month | 10,000 × 30 | 300,000 |
| per month | 0.000243 × 300,000 | $72.90 |

Notice that output is 73% of the per-request cost even though it is fewer tokens than the
input. If you had used the rounded 44 tokens, you would get $72.30, which shows how a rounding
in your spreadsheet becomes a visible error at volume.

### Rate limits

Providers cap usage per account or per key with two kinds of limits:

- **Requests per minute (RPM)**: how many calls you can start.
- **Tokens per minute (TPM)**: how many tokens (input plus output) those calls may use.

Whichever limit you hit first binds. With illustrative limits of 500 RPM and 200,000 TPM:

| workload | tokens per request | requests/min allowed by TPM | binding limit |
|---|---|---|---|
| ticket summaries | about 110 | 200,000 ÷ 110 ≈ 1,818 | RPM (500) |
| RAG answers with long context | 4,000 | 200,000 ÷ 4,000 = 50 | TPM (50) |

The same account handles 500 short requests a minute but only 50 long ones. Adding retrieved
documents to a prompt can cut your throughput by ten times without any code change.

Servers usually enforce limits with something like a **token bucket** (here "token" means a
permit, not a text token). A bucket holds up to *C* permits and refills at *r* permits per
second; each request takes one permit, and a request that finds the bucket empty is rejected
with 429. With *C* = 10 and *r* = 1 per second, a burst of 15 requests at once sends 10
immediately; the other 5 are rejected and would succeed one per second over the next 5 seconds.
The bucket allows short bursts up to *C* while holding the long-run rate to *r*. For capacity
planning, note that 10,000 tickets a day is only 10,000 ÷ 1,440 ≈ 6.9 requests per minute on
average; limits bite at peaks and in batch jobs, not on the daily average.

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

A retry policy answers four questions.

**1. Which errors?** Retry only errors that can succeed later without any change: 429 (rate
limited), 5xx (server trouble), connection resets, and timeouts. Don't retry 400 (bad request),
401/403 (auth), or validation failures; the same request will fail the same way, and each retry
can cost tokens and rate-limit budget.

**2. How long to wait?** **Exponential backoff** doubles the maximum wait after each failure,
so a struggling server gets more breathing room each time. **Full jitter** picks the actual
wait uniformly at random between 0 and that maximum:

```text
delay_n = uniform(0, min(cap, base × 2^(n − 1)))      for retry n = 1, 2, 3, ...
```

- `base` is the first maximum wait (seconds); `cap` is the largest maximum allowed.
- `2^(n − 1)` doubles the maximum each retry; `min(cap, ...)` stops it growing forever.
- `uniform(0, x)` picks any value between 0 and x with equal probability; on average it is x/2.

Without jitter, a thousand clients that failed at the same moment all retry at exactly 1 s,
then exactly 2 s, and hit the server in synchronized waves. Full jitter spreads them across
the whole window.

**Worked example (seeded).** With `base = 1`, `cap = 8`, 4 retries, and
`rng = random.Random(42)`, the formula from exercise 3 gives:

| retry n | max wait = min(8, 1 × 2^(n−1)) | delay drawn | running total |
|---|---|---|---|
| 1 | 1 | 0.639 s | 0.639 s |
| 2 | 2 | 0.050 s | 0.689 s |
| 3 | 4 | 1.100 s | 1.789 s |
| 4 | 8 | 1.786 s | 3.575 s |

The expected total is (1 + 2 + 4 + 8) ÷ 2 = 7.5 s; this seed happened to draw short waits. The
worst case is 15 s. Put that worst case in your latency budget: a user-facing request with a
3 s budget cannot afford four retries of this policy.

**3. How many times?** Bound attempts (here 5) and, better, bound total time. Watch for
**retry amplification**: if three layers (your client, an internal gateway, an SDK) each make
up to 3 attempts, one user request can become 3 × 3 × 3 = 27 provider calls. Retry at one
layer.

**4. Does the server say when?** Some 429 and 503 responses carry a **Retry-After** header
with the number of seconds to wait. When present, wait at least that long instead of your own
computed delay; the server knows its bucket better than you do.

`tenacity.Retrying(retry=retry_if_exception_type(RateLimitError), wait=wait_random_exponential(multiplier=0.1, max=2), stop=stop_after_attempt(5))`
is the production version of 01.03's hand-written decorator. Respect a `Retry-After` header
when the provider sends one. Here `multiplier` plays the role of `base`: the first retry waits
up to 0.1 s and the second up to 0.2 s. The Run It waits of 0.005 s and 0.003 s fall inside
those windows, and the third attempt succeeded.

**Idempotency.** An operation is **idempotent** if doing it twice has the same effect as doing
it once. A plain chat completion has no side effects, so a retry is safe, though a request
that timed out on your side may still have run and been billed on the provider's side. Once
the model's output triggers actions (sending an email, issuing a refund, Module 07 tools),
retrying the whole step can perform the action twice. Make those actions idempotent with an
**idempotency key**: a unique ID per logical operation that the action's service stores, so a
repeated request with the same key is recognized and ignored.

### Caching

Key = SHA-256 of (model, messages, parameters), serialized with sorted keys. Same key → same
stored reply. Here the second identical request took 0.3 ms instead of 391 ms.

Cache only when the same input should give the same output: temperature 0, no time-dependent
context, no per-user data you mustn't share across users. Include *everything* that changes the
answer in the key (model version, system prompt, parameters), or you'll serve stale answers
after a prompt change. Semantic caching (matching *similar* questions) comes in 14.02.

**Key design.** A **cache key** must change whenever the answer could change, and stay the same
when it could not. In practice:

| include in the key | why |
|---|---|
| model name and version | a different model gives different answers |
| every message, including the system prompt | a one-character prompt edit changes the answer |
| parameters (temperature, max_tokens, response format) | `max_tokens=30` and `=60` can return different text |
| a tenant or user ID, when replies use private data | stops one user's answer reaching another |
| a prompt-template version string | lets you invalidate everything on deploy |

`json.dumps(..., sort_keys=True)` makes the serialization **canonical**: two dictionaries with
the same contents always produce the same string, regardless of insertion order. Hashing that
string with SHA-256 gives a fixed-length, file-name-safe key.

**Hit rate math.** The **hit rate** *h* is the fraction of requests served from the cache.
Expected latency and cost are weighted averages:

```text
expected_latency = h × latency_hit + (1 − h) × latency_miss
expected_cost    = (1 − h) × cost_per_call
```

Worked example with an **illustrative** 40% hit rate, the measured hit time of 0.3 ms, the
measured mean of 1,402 ms for a miss, and the mid-size monthly cost of $72.90:

| quantity | arithmetic | result |
|---|---|---|
| expected latency | 0.4 × 0.3 + 0.6 × 1,402 = 0.12 + 841.2 | 841.32 ms |
| monthly cost | 0.6 × $72.90 | $43.74 |
| monthly saving | 0.4 × $72.90 | $29.16 |

The mean drops by 40%, but the tail barely moves. Hits are the fastest 40% of requests, so the
overall p95 falls among the misses: it is the miss distribution's (0.95 − 0.4) ÷ 0.6 ≈ 91.7th
percentile. A cache is a cost tool first and a p95 tool second.

**Invalidation.** Cached answers go stale when the model, prompt, or underlying facts change.
Model and prompt changes are handled by putting them in the key (old entries simply stop being
hit). Fact changes ("what is the return window?" after the policy changed) need a **TTL** (time
to live: entries expire after a fixed time) or explicit deletion when the source data changes.

**Exact vs. semantic caching.** An **exact cache** (this lesson) hits only when the request is
byte-for-byte identical after canonicalization. "What's your return window?" and "How long do I
have to return?" are two misses. A **semantic cache** (14.02) embeds the question and hits when
a stored question is similar enough. It raises the hit rate, but a similarity threshold that is
too loose returns the answer to a *different* question, which is a correctness bug, not a
performance bug.

**Provider prompt caching.** Some providers cache the processed form of a repeated prompt
**prefix** (for example a long system prompt shared by every call) on their side and bill those
input tokens at a discount. It is a different mechanism from a response cache: the model still
generates a fresh answer, but you pay less for the repeated input and prefill is faster.
Exercise 1 models it with a `cached_discount` (default 0.9, meaning cached tokens cost 10% of
the normal input price; real discounts vary by provider). Illustrative example at $1.00 / $4.00
per million: a 2,000-token system prompt, 100 new input tokens, and 50 output tokens.

| | arithmetic | cost |
|---|---|---|
| no prompt caching | (2,100 × 1.00 + 50 × 4.00) ÷ 1,000,000 | $0.0023 |
| 2,000 tokens cached | (2,000 × 0.10 + 100 × 1.00 + 50 × 4.00) ÷ 1,000,000 | $0.0005 |

To benefit, put the stable part of the prompt first and the variable part last, so the shared
prefix is as long as possible.

```mermaid
flowchart LR
    Q[request] --> K[build canonical key]
    K --> L{in cache?}
    L -->|hit| H[return stored reply]
    L -->|miss| R[call with retry policy]
    R --> S[store reply under key]
    S --> A[return reply]
```

*What to notice:* the cache sits in front of the retry policy, so a hit never touches the
provider or its rate limits.

### Why it is designed this way

- **Percentiles over averages**, because the mean mixes typical and outlier requests into a
  number no user experiences. Service-level objectives are written as "p95 under X".
- **Full jitter over fixed or plain exponential delays.** Fixed delays synchronize clients;
  plain exponential delays still synchronize them at each step. Randomizing the whole window
  spreads load at the cost of a less predictable single wait.
- **Exact-match caching first**, because it can never return an answer to a different
  question. Semantic caching is a later optimization with a correctness risk to measure.
- **Token-based pricing and limits**, because a provider's real cost is compute per token, and
  the difference between a 50-token and a 50,000-token request is a thousand times.

### Variants and related ideas

- **Batch APIs**: submit many non-urgent requests at once for lower prices and later results.
- **Streaming** (04.03): doesn't reduce total latency, but cuts perceived latency to TTFT.
- **Circuit breakers**: after many failures, stop calling for a while instead of retrying.
- **Client-side rate limiting**: run your own token bucket so you stay under the provider's
  limits instead of discovering them through 429s.
- **Model routing** (14.03): send easy requests to a cheaper model.

### Failure modes and limits

- **Retry storms.** Unbounded or unjittered retries turn a brief overload into an outage.
  Recognize it as 429 rates rising after the original spike has passed.
- **Hidden retry cost.** Each retry of a request that reached the model can be billed. Log
  attempts per request.
- **Stale or leaked cache entries.** A key missing the system prompt serves old answers; a key
  missing the user ID serves one user's data to another.
- **Caching sampled outputs.** At temperature above 0 the "same" request has many valid
  answers; caching one freezes it and hides the variety you asked for.
- **Percentiles from tiny samples.** p95 from 8 requests is the maximum. Collect hundreds.

### Check your understanding

1. You halve the input tokens of a request with 2,000 input and 400 output tokens. Does latency
   halve? What would?

   <details><summary>Answer</summary>

   Usually not. Prefill processes input in parallel and is fast per token, so most of the time
   is decode of the 400 output tokens. Halving output tokens would roughly halve latency.

   </details>

2. Ten latencies have a mean of 1,488 ms and a p50 of 1,150 ms. What does the gap tell you?

   <details><summary>Answer</summary>

   The distribution has a long right tail: a few slow requests pull the mean up. Report p50
   for the typical case and p95/p99 for the tail.

   </details>

3. Using the formula `delay_n = uniform(0, min(cap, base × 2^(n − 1)))` with base 0.5 s and cap
   4 s, what is the maximum and the expected total wait over 5 retries?

   <details><summary>Answer</summary>

   Maximum waits are 0.5, 1, 2, 4, 4 (capped), summing to 11.5 s. Expected total is half that,
   5.75 s.

   </details>

4. A cache has a 25% hit rate. Misses cost $0.002 each. What is the expected cost per request?

   <details><summary>Answer</summary>

   (1 − 0.25) × $0.002 = $0.0015. Hits cost nothing at the provider.

   </details>

5. Why is it unsafe to retry a step that ends with "send the customer a refund email"?

   <details><summary>Answer</summary>

   The action is not idempotent: a retry after a timeout may send the email twice. Use an
   idempotency key so the email service ignores the repeat, or retry only the model call and
   not the action.

   </details>

## Code Walkthrough

- `percentile()` is a nearest-rank percentile, enough for dashboards. Exercise 2 implements it exactly. The two can differ by one rank: `percentile()` uses Python's `round()`, which rounds halves to even, so for 10 values its p50 is the 6th value where nearest-rank gives the 5th.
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
- **Retrying at every layer.** Three layers of 3 attempts is up to 27 calls per user request. Pick one layer.
- **Ignoring Retry-After.** Your computed backoff may be shorter than the server's window, so the retry fails again.
- **Estimating cost from the daily average only.** Rate limits and bills are driven by peaks, long prompts, and retries.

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
