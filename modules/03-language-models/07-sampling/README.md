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

## Where You've Seen This

API parameters `temperature` and `top_p` are on every LLM endpoint. Teams use temperature 0 for
extraction, classification, and tool calls (they want the same structured answer every time),
around 0.7 for conversational replies, and higher for brainstorming. Code assistants often
sample several candidates and pick the best.

## How It Actually Works

### Temperature

P(token i) = exp(zᵢ / T) / Σⱼ exp(zⱼ / T)

Dividing the logits by T < 1 stretches the gaps between them, so the top token takes more
probability. T > 1 shrinks the gaps, flattening toward uniform. T → 0 is greedy.

| token | T=0.2 | T=0.7 | T=1.0 | T=1.5 |
|---|---|---|---|---|
| shipped | 0.73 | 0.47 | 0.38 | 0.29 |
| delivered | 0.27 | 0.35 | 0.31 | 0.26 |
| cancelled | 0.00 | 0.07 | 0.10 | 0.12 |
| eaten | 0.00 | 0.00 | 0.01 | 0.02 |

Entropy rises from 0.86 bits at T=0.2 to 2.67 bits at T=1.5. Over 1,000 samples at T=1.5,
"eaten" appeared 22 times and "launched" 8, the kind of tail token that derails a reply.

### Top-k and top-p

- **Top-k:** keep the k most likely tokens and renormalize. Simple, but k=3 is too strict when the model is unsure and too loose when it's certain.
- **Top-p (nucleus):** keep the smallest set of most-likely tokens whose probabilities add up to at least p, then renormalize. With p=0.9 here, five tokens survive. On a confident distribution, the same p might keep one.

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

### Why outputs vary

1. **Sampling is random by design** (T > 0). Seeds help only where a provider supports them.
2. **Floating-point arithmetic** isn't associative: GPU kernels sum in different orders depending on batch size and hardware, so near-tied logits can flip even at temperature 0, and one changed token changes everything after it.
3. **Model updates.** Providers revise models behind the same alias. Pin dated model versions.

So in software built on LLMs, test against fakes (`FakeLLM`, Module 04), validate outputs
structurally (01.05, 04.04), and evaluate statistically (Module 12) rather than with exact
string matches.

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
