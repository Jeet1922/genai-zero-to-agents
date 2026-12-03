# 03.07 — Sampling: Temperature, Top-k, Top-p
> Prerequisites: [03.06](../06-running-a-local-model/README.md) | Time: 40 min | Requires: local
> Library versions: numpy 2.5.5

## Learning Objectives

You will be able to:

1. Explain greedy decoding vs. sampling, and when each fits.
2. Apply temperature to logits and predict its effect on the distribution.
3. Implement top-k and top-p (nucleus) filtering.
4. Choose sampling settings for extraction, chat, and brainstorming tasks.
5. List the reasons LLM outputs vary between runs, even at temperature 0.

## Connecting to What You Know

The model returns a probability distribution; **decoding** is the policy that turns it into one
token. It's a load-balancing decision: always pick the top server (greedy, deterministic, can
get stuck in loops), pick in proportion to weights (sampling, varied), or pick among only the
top few (top-k / top-p, varied but safe). Temperature is a knob that sharpens or flattens the
weights before you pick.

## The Big Idea (Plain English)

Ask a careful friend to finish "Your order has been…" and they'll always say "shipped". Ask a
creative friend and you might get "delayed", "refunded", or "eaten by a bear". Temperature
moves the model between those personalities. Top-k and top-p remove the silliest options before
it chooses.

Make it concrete with a raffle. The model hands you a bag of raffle tickets: "shipped" has 38
tickets, "delivered" 31, and so on down to "launched" with a fraction of one. Greedy decoding
ignores the draw and always announces the name with the most tickets. Sampling shakes the bag
and draws one. Temperature is a photocopier applied before the draw: below 1 it gives extra
copies to names that already have many tickets, above 1 it tops up the names with few. Top-k
says "only the k names with the most tickets stay in the bag". Top-p says "keep the most
popular names until they hold at least, say, 90% of all tickets; throw the rest out". A seed is
recording the exact shake, so you can replay the same draws later.

The analogy breaks down in two ways. A raffle draws once; a model draws once per token, and
each draw changes the next bag, because the chosen token becomes part of the input. So one odd
draw early on can change the whole reply. And the model does not "know" which names are silly:
the filters only remove names with few tickets, which are usually, but not always, the bad ones.

## Where You've Seen This

API parameters `temperature` and `top_p` are on every LLM endpoint. Teams use temperature 0 for
extraction, classification, and tool calls (they want the same structured answer every time),
around 0.7 for conversational replies, and higher for brainstorming. Code assistants often
sample several candidates and pick the best.

## How It Actually Works

### The problem

A language model never outputs text. It outputs a score for every token in its vocabulary
(03.06's model gives 49,152 of them each step). Something outside the model must turn that
distribution into one chosen token, and the choice of policy has visible effects.

- **Always take the top token** and the output is the same every time. That is right for
  extraction, but long greedy outputs often fall into loops ("I'm sorry. I'm sorry. I'm sorry.")
  because once a phrase is likely, repeating it makes it more likely.
- **Draw in proportion to the probabilities** and the output varies, but every so often you
  draw a token from the long tail. In Step 4 at T=1.0, 1,000 draws produced "lost" 23 times,
  "eaten" 4 times, and "launched" 4 times after "Your order has been". One bad token early in a
  reply derails everything after it, because every later token is conditioned on it.

**Decoding** strategies are the policies in between. This lesson covers the knobs that every
API exposes: temperature, top-k, and top-p.

### Intuition, built step by step

1. Start from the model's raw scores, the **logits** z₁ … z_V (one per vocabulary item, any real
   number). Softmax (03.03) turns them into probabilities that add up to 1.
2. **Greedy decoding** picks the token with the highest logit. No randomness.
3. **Sampling** draws a token at random, with each token's chance equal to its probability.
   Like spinning a wheel where each token's slice is its probability.
4. **Temperature** resizes the slices before the spin: it makes big slices bigger and small
   slices smaller (T < 1), or evens them out (T > 1).
5. **Truncation** (top-k, top-p) removes the smallest slices entirely, then rescales the rest so
   the wheel is full again.
6. A **seed** fixes the random number generator, so the same spins happen in the same order.

### Precise definition

**Softmax with temperature.** For logits z₁ … z_V and a temperature T > 0:

P(i) = exp(zᵢ / T) / Σⱼ exp(zⱼ / T)

- zᵢ is token i's logit, V is the vocabulary size, and Σⱼ sums over all V tokens.
- Dividing by T scales every gap between logits by 1/T. Since softmax only cares about gaps,
  T = 0.5 doubles every gap (sharper), T = 2 halves every gap (flatter).
- As T → 0, the top token's probability → 1: this is greedy. As T → ∞, every token gets 1/V.
- An equivalent view: dividing the logits by T is the same as raising every probability to the
  power 1/T and renormalizing.
- In code you subtract the largest logit before exp (`z - z.max()` in `softmax_t()`). The
  result is the same, and exp never overflows.

**Top-k.** Sort tokens by probability, keep the k largest, set the rest to 0, and divide the kept
values by their sum.

**Top-p (nucleus).** Sort tokens by probability, descending. Keep the shortest prefix whose
cumulative probability is at least p (0 < p ≤ 1), zero the rest, and renormalize.

**Entropy** measures how spread out a distribution is, in **bits**:

H = −Σᵢ P(i) · log₂ P(i)

- A certain distribution (one token at 1.0) has H = 0.
- A uniform distribution over m tokens has H = log₂ m; for 9 tokens that is about 3.17 bits.
- One bit is the uncertainty of a fair coin flip. An entropy of 2 bits feels like choosing
  among about 2² = 4 equally likely options.

```mermaid
flowchart LR
    L[logits] --> T["/ temperature"]
    T --> S[softmax]
    S --> K["top-k filter (optional)"]
    K --> P["top-p filter (optional)"]
    P --> R[renormalize]
    R --> D[random draw]
```

*What to notice:* the filters come after temperature. Libraries apply them in this order.

### Worked example by hand

#### Temperature on three logits

Take logits z = [2, 1, 0] for tokens A, B, C.

| | T = 0.5 | T = 1 | T = 2 |
|---|---|---|---|
| z / T | [4, 2, 0] | [2, 1, 0] | [1, 0.5, 0] |
| exp(z / T) | [54.598, 7.389, 1.000] | [7.389, 2.718, 1.000] | [2.718, 1.649, 1.000] |
| sum | 62.987 | 11.107 | 5.367 |
| P(A), P(B), P(C) | 0.867, 0.117, 0.016 | 0.665, 0.245, 0.090 | 0.506, 0.307, 0.186 |

Each probability is one exp value divided by the sum, for example 7.389 / 11.107 = 0.665.
Halving the temperature moved A from 0.665 to 0.867; doubling it moved A down to 0.506.

#### Entropy of the same three distributions

Each term is −P · log₂ P. For T = 1: −0.665 × log₂ 0.665 = −0.665 × (−0.588) = 0.391, then
−0.245 × (−2.031) = 0.497, then −0.090 × (−3.473) = 0.313.

| | T = 0.5 | T = 1 | T = 2 |
|---|---|---|---|
| terms | 0.179 + 0.363 + 0.095 | 0.391 + 0.497 + 0.313 | 0.497 + 0.523 + 0.452 |
| H (bits) | 0.64 | 1.20 | 1.47 |

The maximum for three tokens is log₂ 3 ≈ 1.58 bits. Higher temperature means higher entropy:
more uncertainty about which token comes out.

#### Top-k and top-p on five probabilities

Take P = [0.50, 0.20, 0.15, 0.10, 0.05], already sorted.

- **Top-k with k = 2.** Keep 0.50 and 0.20, sum 0.70. Renormalize: 0.50 / 0.70 = 0.714 and
  0.20 / 0.70 = 0.286.
- **Top-p with p = 0.8.** Cumulative sums: 0.50, 0.70, 0.85, 0.95, 1.00. The first one that
  reaches 0.8 is 0.85, at the third token, so keep three. Renormalize by 0.85: 0.588, 0.235,
  0.176.
- **Top-p with p = 0.5.** The first cumulative sum, 0.50, already reaches 0.5: keep one token.
  That is greedy.

The entropy of P itself is 0.500 + 0.464 + 0.411 + 0.332 + 0.216 = 1.92 bits (the five terms
−P · log₂ P). A uniform distribution over five tokens would have log₂ 5 ≈ 2.32 bits.

### The lesson's distribution

Now the realistic case: nine candidate words after "Your order has been", with logits from
+3.1 ("shipped") down to −2.0 ("launched").

| token | T=0.2 | T=0.7 | T=1.0 | T=1.5 |
|---|---|---|---|---|
| shipped | 0.73 | 0.47 | 0.38 | 0.29 |
| delivered | 0.27 | 0.35 | 0.31 | 0.26 |
| cancelled | 0.00 | 0.07 | 0.10 | 0.12 |
| eaten | 0.00 | 0.00 | 0.01 | 0.02 |

Entropy rises from 0.86 bits at T=0.2 to 2.67 bits at T=1.5. Over 1,000 samples at T=1.5,
"eaten" appeared 22 times and "launched" 8, the kind of tail token that derails a reply.

In Step 3, top-k = 3 keeps shipped, delivered, and cancelled, which together hold about 0.79
of the probability, and rescales them to 0.48, 0.39, and 0.13. Top-p = 0.9 keeps five tokens:
their cumulative probability first reaches 0.9 at "delayed" (about 0.93). After filtering,
Step 4's 1,000 samples at T=1.0 with top-p=0.9 contain only those five words, and "eaten" and
"launched" never appear.

### Greedy, beam search, and sampling

**Greedy** picks the best next token, which is not always the start of the best sequence. A
small example with two steps of choices after "Your order":

| first token | P | best second token | P | sequence probability |
|---|---|---|---|---|
| has | 0.5 | been | 0.4 | 0.5 × 0.4 = 0.20 |
| was | 0.4 | shipped | 0.9 | 0.4 × 0.9 = 0.36 |

Greedy takes "has" (0.5 > 0.4) and ends with probability 0.20. **Beam search** keeps the B most
probable partial sequences (the **beam width**) at every step instead of one. With B = 2 it
keeps both "has" and "was", expands each, and finds "was shipped" at 0.36.

Beam search fits tasks with one correct output, such as translation and speech recognition.
For open-ended text it tends to produce bland, repetitive output, because the most probable
sequence of a language model is often generic. Most chat APIs therefore use sampling with
temperature and top-p, and do not offer beam search.

### Repetition

Greedy and low-temperature decoding can lock into loops: a repeated phrase raises the
probability of repeating it again. Libraries and APIs offer penalties that edit the logits
before sampling:

- **Repetition penalty** (in `transformers`): for every token already in the text, divide its
  logit by a factor such as 1.2 if it is positive, or multiply it by 1.2 if it is negative. A
  logit of 3.1 becomes 2.58; a logit of −1.0 becomes −1.2.
- **Frequency penalty** (on many APIs): subtract a constant times the number of times the token
  has appeared.
- **Presence penalty**: subtract a constant once if the token has appeared at all.

Use them sparingly. A strong penalty also punishes words that must repeat, such as a product
name or a JSON key.

### Seeds and why outputs vary

A **seed** is the starting value of the random number generator. In `main.py`,
`np.random.default_rng(seed)` with the same seed reproduces the same draws exactly, and
different seeds give different sequences (Step 5, checked in `test_lesson.py`). Even so, outputs
from a hosted model can vary for three reasons:

1. **Sampling is random by design** (T > 0). Seeds help only where a provider supports them.
2. **Floating-point arithmetic** isn't associative: GPU kernels sum in different orders depending on batch size and hardware, so near-tied logits can flip even at temperature 0, and one changed token changes everything after it.
3. **Model updates.** Providers revise models behind the same alias. Pin dated model versions.

So in software built on LLMs, test against fakes (`FakeLLM`, Module 04), validate outputs
structurally (01.05, 04.04), and evaluate statistically (Module 12) rather than with exact
string matches.

### Why it is designed this way

- **Why divide the logits?** It is one number that moves smoothly between greedy (T → 0) and
  uniform (T → ∞), and it keeps the order of the tokens. Adding a constant to all logits would
  do nothing, because softmax only depends on the gaps.
- **Why truncate at all?** A vocabulary has tens of thousands of tokens, and each tail token is
  unlikely, but together they hold real probability. At T=1.0 in this lesson, the four
  smallest tokens hold about 7%. Across a 300-token reply, a few tail draws become almost
  certain unless you cut the tail.
- **Why top-p over top-k?** A fixed k cannot fit both cases. When the model is sure (one token
  at 0.97), k = 3 still admits two bad options. When it is unsure (twenty plausible tokens),
  k = 3 throws good ones away. Top-p keeps few tokens when the model is confident and many when
  it is not.

### Variants and related ideas

- **Min-p**: keep tokens whose probability is at least a fraction (for example 0.1) of the top
  token's probability. Like top-p, it adapts to confidence.
- **Constrained decoding**: set the logit of every token that would break a JSON Schema or
  grammar to −∞ before sampling, so the output is always valid. Used by structured-output
  features (04.04).
- **Best-of-n**: sample several complete answers and pick one with a scorer, such as a test
  suite or a reward model (03.08).

### Failure modes and limits

- **Degenerate repetition** at low temperature: the same phrase over and over. Raise the
  temperature slightly or add a mild penalty.
- **Incoherence** at high temperature: early tail tokens send the reply off topic. Lower T or
  add top-p.
- **Invalid structure**: any T > 0 can produce a stray token that breaks JSON. Use T = 0 and
  validation, or constrained decoding.
- **Temperature cannot add knowledge.** It only reshapes the model's own distribution. If the
  right answer has low probability, no setting makes the model reliably produce it.

### Check your understanding

1. Logits are [1, 0] for two tokens. What are the probabilities at T = 1 and at T = 0.5?

<details><summary>Answer</summary>

T = 1: exp(1) = 2.718 and exp(0) = 1, sum 3.718, so 0.731 and 0.269. T = 0.5: logits become
[2, 0], exp gives 7.389 and 1, sum 8.389, so 0.881 and 0.119.

</details>

2. With P = [0.40, 0.30, 0.20, 0.10], which tokens does top-p = 0.75 keep, and what are their
   new probabilities?

<details><summary>Answer</summary>

Cumulative sums are 0.40, 0.70, 0.90, 1.00. The first to reach 0.75 is 0.90, so keep three
tokens. Divide by 0.90: 0.444, 0.333, 0.222.

</details>

3. What is the entropy of a fair coin, and of a distribution with four equally likely tokens?

<details><summary>Answer</summary>

Coin: −2 × 0.5 × log₂ 0.5 = 1 bit. Four equal tokens: log₂ 4 = 2 bits.

</details>

4. You extract invoice fields as JSON. Which settings do you use, and why does the output still
   need validation?

<details><summary>Answer</summary>

Temperature 0 (or close to it), so the most likely token is chosen at every step. Validation is
still needed because the most likely output can still be wrong or malformed, and hosted models
are not exactly deterministic at temperature 0 (floating-point effects and model updates).

</details>

## Code Walkthrough

- `softmax_t()` divides by `max(temperature, 1e-6)` so T=0 behaves as greedy without dividing by zero.
- `top_p()` sorts probabilities descending, takes a cumulative sum, and uses `np.searchsorted` to find where it crosses p.
- `sample_counts()` draws 1,000 tokens with `rng.choice(..., p=probs)` and counts them.
- Step 5 shows that the same settings with different seeds give different sequences, while the same seed reproduces exactly (tested in `test_lesson.py`).

## Run It

```bash
uv run python modules/03-language-models/07-sampling/main.py
```

Output (captured in CI; trimmed):

```text
[Step 3] Top-k and top-p cut off the unlikely tail
------------------------------------------------------------------------
  token      T=1   top-k=3  top-p=0.9
  ---------  ----  -------  ---------
  shipped    0.38  0.48     0.41
  delivered  0.31  0.39     0.34
  cancelled  0.10  0.13     0.11
  refunded   0.08  -        0.08
  delayed    0.06  -        0.06
  updated    0.04  -        -
  lost       0.02  -        -
  eaten      0.01  -        -
  launched   0.00  -        -

[Step 4] 1,000 samples under each setting
------------------------------------------------------------------------
  greedy (T -> 0)              {'shipped': 1000}
  T=0.7                        {'shipped': 477, 'delivered': 329, 'cancelled': 82, 'refunded': 43, 'delayed': 38, 'updated': 22, 'lost': 5, 'eaten': 4}
  T=1.0                        {'shipped': 388, 'delivered': 292, 'cancelled': 101, 'refunded': 88, 'delayed': 49, 'updated': 51, 'lost': 23, 'eaten': 4, 'launched': 4}
  T=1.5                        {'shipped': 296, 'delivered': 262, 'cancelled': 107, 'refunded': 96, 'delayed': 91, 'updated': 64, 'lost': 54, 'eaten': 22, 'launched': 8}
  T=1.0, top-p=0.9             {'shipped': 423, 'delivered': 303, 'cancelled': 126, 'refunded': 80, 'delayed': 68}
```

## Experiment

1. Find the temperature where "delivered" is sampled as often as "shipped".
2. Make the distribution confident (set the first logit to 8.0). How many tokens does top-p=0.9 keep now? And top-k=3?
3. With 03.06's model, generate the chat reply at temperatures 0, 0.7, and 1.5 (`do_sample=True, temperature=...`). Which would you send to a customer?
4. Draw 20 samples at T=0.7 and count distinct sequences of 5 tokens. How often do two match?

## Exercises

Open `exercises.py`.

1. **Easy:** `apply_temperature(logits, t)`, including the T=0 greedy case.
2. **Medium:** `nucleus(probs, p)`.
3. **Hard:** `sample(logits, temperature, top_k, top_p, rng)`: the full pipeline in library order.

```bash
uv run pytest modules/03-language-models/07-sampling --target=exercises
```

## Common Pitfalls

- **High temperature for structured output.** JSON and tool calls should use temperature 0 (or low).
- **Tuning temperature and top-p together blindly.** Change one at a time. Many providers recommend adjusting only one.
- **Expecting temperature 0 to be deterministic.** It's nearly so, not exactly (see above).
- **Applying filters in a different order.** Top-k or top-p before temperature keeps a different set of tokens than the library order (temperature, then top-k, then top-p). Match the library when you reimplement it.
- **Forgetting to renormalize.** After zeroing tokens, the kept probabilities no longer add up to 1, and `rng.choice(..., p=...)` raises an error.
- **Exact-match tests on model output.** Use fakes in unit tests and validate structure or meaning in evals.

## Industry Reality Check

- **Established:** temperature and top-p on every API. Temperature 0 for extraction and tools, moderate values for chat.
- **Emerging:** constrained decoding (only tokens that keep the output valid against a JSON Schema or grammar), and min-p sampling (keep tokens above a fraction of the top probability).
- **Likely hype:** "a higher temperature makes the model more creative." It makes it more *random*. Better prompts or a better model add creativity; temperature only adds variance.

## Key Takeaways

- Decoding turns a distribution into a choice: greedy takes the top token, sampling draws in proportion to probability.
- Temperature divides the logits: below 1 sharpens, above 1 flattens.
- Top-k keeps a fixed number of tokens; top-p keeps a probability mass and adapts to the model's confidence.
- Use low temperature for structured output and moderate temperature for conversation.
- Outputs vary from sampling, floating-point effects, and model updates, so test with fakes and evaluate statistically.

## Go Deeper

- 📄 **The Curious Case of Neural Text Degeneration**, Holtzman et al., 2019 (Advanced). The paper that introduced nucleus (top-p) sampling, and why greedy text repeats itself. [arxiv.org](https://arxiv.org/abs/1904.09751)
- 🛠 **Generation strategies**, transformers documentation (Intermediate). Every decoding parameter, with examples. [huggingface.co](https://huggingface.co/docs/transformers/generation_strategies)
- 📄 **Defeating Nondeterminism in LLM Inference**, Thinking Machines Lab (Advanced). Why temperature 0 isn't deterministic in practice, and what it takes to fix it. [thinkingmachines.ai](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

## Next

[03.08 — How Modern LLMs Are Trained](../08-how-llms-are-trained/README.md)
