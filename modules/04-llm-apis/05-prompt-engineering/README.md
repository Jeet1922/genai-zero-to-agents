# 04.05 — Prompt Engineering, Measured
> Prerequisites: [04.04](../04-structured-outputs/README.md) | Time: 1 h 15 min | Requires: local (Ollama; about 2 minutes of model calls)
> Library versions: ollama 0.6.4

## Learning Objectives

You will be able to:

1. Apply zero-shot, instruction-plus-definitions, few-shot, and chain-of-thought prompting.
2. Compare prompt variants on a labeled set by accuracy, latency, and token cost.
3. Write prompt templates and robust output parsers.
4. Decompose a task and choose examples dynamically.
5. Explain why prompts must be re-measured when the model changes.

## Connecting to What You Know

A prompt is code whose behavior you can't read off the page, only observe. So treat prompt
changes like performance changes: hypothesis, controlled change, benchmark on a fixed
dataset, keep or revert. `EVAL_SET` is a small regression suite; each prompt variant is a
candidate build.

Three more habits carry over directly:

- **A/B testing.** Comparing two prompts is an A/B test with a small sample. You already know
  that a 1-point difference on 24 users means nothing; the same applies to 24 messages.
- **Test-set hygiene.** You don't tune code against the exact inputs of the acceptance test and
  then call the test passed. Prompts overfit the same way, so keep tuning examples and
  evaluation examples separate.
- **Pipelines of small functions.** A long prompt that does five things is a function with
  five responsibilities. Splitting it into steps, each with its own check, is the same refactor
  you would do to any function that is hard to test.

## The Big Idea (Plain English)

Imagine handing a stack of customer letters to a capable new hire on their first morning, and
asking them to sort the letters into bins. If you only say "sort these", they invent their own
bins: "angry", "about boots", "urgent". Their sorting may be sensible, but it is useless to you,
because you can't route their bins to your teams.

Now add one thing at a time. First, label six bins and write one line on each bin saying what
goes in it ("returns: sending items back, exchanges"). The new hire stops inventing bins and
stops agonizing over the borderline letters, because the rules settle them. Next, put one
already-sorted example letter on top of each bin. Now they can match by resemblance as well as
by rule. Finally, ask them to write one sentence of reasoning on a sticky note before dropping
each letter in a bin. They slow down, and they catch a few letters they would have misfiled.
You find out which of these steps helped by checking their work against a pile of letters you
have already sorted yourself, and you change one instruction at a time so you know which one
made the difference.

The model is that new hire, with one big difference: it forgets everything after each letter.
Every call starts from zero, so the bin labels, rules, and examples must be on the page every
single time. That is why prompts get long, and why their length shows up on the bill (04.06).

Where the analogy breaks down: a person *understands* your rules and can ask you a question
when they are unclear. A language model never asks; it continues the text you gave it in the
way that looks most likely, given everything it saw in training. A rule that a person would
read charitably can push the model in an odd direction, and the "reasoning" sticky note is
more text the model generates, not a window into how it decided. That is why you measure
prompts instead of trusting how sensible they read.

## Where You've Seen This

Teams building LLM features iterate on prompts against labeled examples before shipping, and
keep those examples as regression tests when they upgrade models. Prompt templates live in
version control next to code. Few-shot example selection by similarity powers many production
classifiers and extractors.

## How It Actually Works

### The problem

Variant 1 below asks "What category is this customer message?" and nothing else. On the 24
labeled messages it scored 33%, took 1.27 s per call, and produced 36 output tokens per answer
on average. The model was not "bad at the task". It had no way to know which categories
exist, what they mean, or what shape the answer should take. So it answered in sentences, used
its own words ("an exchange request", "delivery issue"), and the parser could not map most
replies to one of the six labels. A support router built on that prompt would misroute two
messages in three.

The fix is not a magic phrase. It is to understand *why* text in the prompt changes the
output, and then to add text that removes specific failure causes, measuring each addition.

### Intuition, built step by step

**Step 1: the model continues text.** From 03.03 and 03.07 you know that a language model
takes a sequence of tokens and outputs a probability for every possible next token. Generation
repeats that: pick a token, append it, predict again. There is no separate "instruction
channel". The system prompt, your rules, the examples, and the user's message are all one
token sequence, and the model's next-token probabilities are **conditioned on** (computed
from) every token in it.

**Step 2: the prompt is the only input you control.** The model's weights are fixed when you
call it. The only thing that differs between a good answer and a bad one is the token sequence
you send (plus sampling settings such as temperature, which this lesson pins to 0). So prompt
engineering is the craft of choosing a token sequence that makes the correct continuation the
most likely one.

**Step 3: context reshapes the probabilities.** Suppose, purely as an illustration, the model
has just read a message about swapping boots. After a bare question, plausible next tokens
include "The", "This", and "It", each starting a sentence. After a prompt that ends with
`Category:`, those tokens become unlikely and the six label names become likely, because in
training data the text after "Category:" is almost always a short label. You did not teach the
model anything new; you moved it into a part of its learned distribution where short labels
are the normal continuation.

**Step 4: in-context learning.** **In-context learning** is the model's ability to pick up a
task from instructions or examples placed in the prompt, with no change to its weights. It
works because training text is full of patterns like "question, answer, question, answer".
Given a few pairs, the most likely continuation of a new "question" is an answer in the same
style and mapping. The learning lasts for exactly one call. Remove the examples and the
behavior goes with them.

**Step 5: each technique removes one cause of error.** With steps 1 to 4 in mind, each
technique has a mechanism you can name:

| technique | mechanism | failure it removes |
|---|---|---|
| allowed labels and definitions | narrows which continuations are plausible and settles borderline meanings | invented labels; "refund" read as billing instead of returns |
| strict output format | makes a short label the most likely continuation; ends generation early | prose answers the parser can't read; long, slow outputs |
| few-shot examples | shows the input → output mapping and the exact output style | inconsistent casing or wording; confusions the definitions didn't settle |
| reasoning before the answer | gives the model intermediate tokens to compute with before it commits to a label | snap decisions on messages that need one inference step |

The last row needs one more sentence. The model does a fixed amount of computation per
generated token (one forward pass through all layers, 03.05). A one-token answer gets one
pass's worth of work. Writing a sentence of reasoning first means the final label token is
conditioned on extra tokens that already state the key fact ("the customer wants a different
size of the same item, which is an exchange"). The reasoning is not free: each of those tokens
costs a forward pass, which is why variant 4 is slower.

### Precise definition

A **prompt template** is a string with named placeholders, rendered once per input. Here each
template is a `string.Template` with a `$text` placeholder. A **prompt variant** is one
template plus fixed settings (model, temperature 0, `max_tokens=80`).

**Zero-shot** prompting gives instructions and no examples. **Few-shot** prompting adds *k*
labeled examples (here *k* = 6, one per label). **Chain-of-thought** prompting asks for
reasoning before the final answer, and the parser reads only the final answer line.

An **evaluation set** (or **labeled set**) is a fixed list of (input, correct label) pairs
that the prompt was not tuned on. For a variant evaluated on *n* labeled messages:

```text
accuracy = k / n
```

- *k* is the number of messages whose parsed label equals the correct label. A reply that
  can't be parsed counts as wrong.
- *n* is the size of the evaluation set (here 24).
- The formula gives the fraction of messages handled correctly, a number from 0 to 1.

Accuracy on 24 messages is an estimate of accuracy on all future messages. To say how far off
that estimate might be, use a **confidence interval**: a range that, built the same way over
many samples, contains the true accuracy 95% of the time. For proportions with small *n*, the
**Wilson score interval** behaves well:

```text
p̂      = k / n
center = (p̂ + z²/(2n)) / (1 + z²/n)
half   = z · sqrt( p̂(1 − p̂)/n + z²/(4n²) ) / (1 + z²/n)
interval = center ± half
```

- *p̂* ("p-hat") is the observed accuracy.
- *z* = 1.96 is the multiplier for 95% confidence (from the normal distribution).
- `p̂(1 − p̂)/n` is the variance of an observed proportion: biggest at 50%, zero at 0% or 100%.
- The `z²` terms pull the center slightly toward 50% and widen the interval when *n* is small.
  That is what keeps Wilson sensible at 22/24 or 24/24, where the simpler "p̂ ± 1.96 · standard
  error" interval runs past 100%.

### Worked example 1: one ticket through all four variants

Take the evaluation message "Can I swap these boots for a larger pair?" (correct label:
`returns`). It sits on the boundary between `returns` and `sizing`, which makes it a good test.
Prompt sizes below use this lesson's rough estimate of four characters per token; the replies
are **illustrative**, written to show typical behavior, not copied from a run. The parsed
labels are what `parse_label()` actually returns for those reply strings.

| variant | prompt length | illustrative reply | `parse_label()` | correct? |
|---|---|---|---|---|
| 1 zero-shot, bare | 82 chars ≈ 21 tokens | "This customer is asking about exchanging footwear for a different size. It falls under the category of an exchange request." | `None` | no |
| 2 + label list and rules | 582 chars ≈ 146 tokens | "returns" | `returns` | yes |
| 3 + few-shot examples | 1,007 chars ≈ 252 tokens | "returns" | `returns` | yes |
| 4 + think step by step | 640 chars ≈ 160 tokens | "The customer wants to exchange boots for a bigger pair, which is an exchange.\nCategory: returns" | `returns` | yes |

What to take from each row:

- **Variant 1.** The reply contains the word "category", but not "category:" followed by a
  label, and none of the six label names appear. The parser returns `None`, which counts as
  wrong. The model did understand the message; the system still failed.
- **Variant 2.** The definition line "returns: sending items back, exchanges, ..." settles the
  boundary case, and "Reply with only the category name" makes a one-word reply the likely
  continuation. The prompt is about 7 times longer, but the answer is about 2 tokens instead of
  36, which is why variant 2 was four times *faster* (0.30 s vs. 1.27 s). Processing prompt
  tokens is much cheaper per token than generating output tokens (04.03, 04.06).
- **Variant 3.** The prompt ends with `Category:`, exactly like the six examples above it, so
  the continuation pattern is unmistakable. It is the longest prompt and still nearly as fast
  as variant 2.
- **Variant 4.** The reasoning sentence states the deciding fact ("an exchange") before the
  label. The parser reads the explicit `Category:` line. The cost is roughly 25 extra output
  tokens per message.

Two more parser cases show why the parser is part of the system. A reply of
"Category: Exchange" parses to `None`, because "exchange" is not an allowed label. A reply of
"The customer has a sizing question about returns." parses to `sizing`, because the fallback
picks the label mentioned first. Both are reasons to count unparseable replies separately and
to read a sample of the raw replies.

### The four variants, measured

| Variant | Adds |
|---|---|
| 1 zero-shot, bare | "What category is this customer message?" |
| 2 + label list and rules | allowed labels, a one-line definition per label, and "reply with only the category name" |
| 3 + few-shot examples | six labeled examples, one per category |
| 4 + think step by step | "write one sentence of reasoning, then `Category: <name>`" |

Measured on 24 new-phrasing messages, `qwen2.5:1.5b`, temperature 0:

| prompt | accuracy | s / call | output tokens |
|---|---|---|---|
| 1 zero-shot, bare | 33% | 1.27 | 36 |
| 2 + label list and rules | 88% | 0.30 | 2 |
| 3 + few-shot examples | 92% | 0.33 | 2 |
| 4 + think step by step | 100% | 1.03 | 27 |

- **Definitions and a strict output format** gave the biggest jump (33% → 88%), and *cut* latency four-fold, because the model answered in 2 tokens instead of a paragraph.
- **Few-shot** added a little (88% → 92%).
- **Reasoning** reached 100% on this set, at more than three times the latency and about 13× the output tokens of variant 3. Whether that trade is worth it depends on what an error costs.
- **24 examples is a smoke test.** Worked example 2 shows that the 95% confidence interval on 22/24 correct spans about 74–98%. Use hundreds of examples to decide between close variants (06.07, 12.01).

```mermaid
flowchart LR
    D[labeled set] --> V1[variant 1] & V2[variant 2] & V3[variant 3] & V4[variant 4]
    V1 & V2 & V3 & V4 --> P[parse label]
    P --> S["score: accuracy, latency, tokens"]
    S --> K{keep the best<br/>trade-off}
```

*What to notice:* the parser is part of the system. Variant 1 lost points partly because its
free-form answers couldn't be mapped to a label.

### Worked example 2: how sure can 24 messages make you?

On 24 messages, 88% is 21 correct, 92% is 22 correct, and 100% is 24 correct. Variant 3 beat
variant 2 by exactly one message. Compute the Wilson interval for 22/24 by hand, with
*z* = 1.96:

| quantity | arithmetic | value |
|---|---|---|
| p̂ | 22 / 24 | 0.91667 |
| z² | 1.96 × 1.96 | 3.8416 |
| z²/n | 3.8416 / 24 | 0.16007 |
| z²/(2n) | 3.8416 / 48 | 0.08003 |
| denominator | 1 + 0.16007 | 1.16007 |
| center | (0.91667 + 0.08003) / 1.16007 = 0.99670 / 1.16007 | 0.85917 |
| p̂(1 − p̂)/n | 0.91667 × 0.08333 / 24 | 0.0031829 |
| z²/(4n²) | 3.8416 / 2,304 | 0.0016674 |
| sqrt of the sum | sqrt(0.0031829 + 0.0016674) = sqrt(0.0048502) | 0.069644 |
| half-width | 1.96 × 0.069644 / 1.16007 = 0.13650 / 1.16007 | 0.11767 |
| interval | 0.85917 ± 0.11767 | 0.7415 to 0.9768 |

So 22/24 is consistent with a true accuracy anywhere from about 74% to 98%. The same arithmetic
gives about 69%–96% for 21/24 and about 86%–100% for 24/24. The intervals for variants 2, 3, and
4 overlap heavily, so this run cannot tell you which of them is best. It does tell you that
variant 1 (8/24, interval about 18%–53%) is worse than all the others, because its interval
does not overlap theirs.

For comparison, the simpler interval p̂ ± 1.96 × sqrt(p̂(1 − p̂)/n) gives 0.917 ± 0.111, an
upper bound of 102.7%. An accuracy above 100% is impossible, which is the reason to prefer
Wilson at small *n* or near 0% and 100%.

A useful rule of thumb follows from the formula: the half-width shrinks with the square root of
*n*. Four times as many examples roughly halves the interval. To separate two prompts that
differ by a few points, you need a few hundred labeled examples, not a few dozen.

### The evaluation loop

```mermaid
flowchart TB
    A[collect labeled examples] --> B["split: dev set (tune on) and test set (report on)"]
    B --> C[baseline prompt]
    C --> D[change ONE thing]
    D --> E[score on dev set: accuracy, parse failures, latency, tokens]
    E --> F{better beyond<br/>the noise?}
    F -->|yes| G[keep the change]
    F -->|no| H[revert]
    G & H --> D
    G --> I[final check on the test set, once]
```

*What to notice:* the test set is used once, at the end; every tuning decision is made on the
dev set.

**Why one change at a time.** If you add definitions *and* examples *and* a format rule in one
edit and accuracy rises 20 points, you don't know which part helped, and one of them may have
hurt. Changes also interact: few-shot examples matter less once definitions settle the
boundaries, which is what the 88% → 92% step suggests. One change per measurement is the same
discipline as changing one configuration flag per benchmark run.

**Overfitting a prompt to the evaluation set.** Each time you look at the failures on a set
and add a rule to fix them, the prompt learns that set a little better. After twenty rounds,
the prompt may contain a rule for every one of the 24 messages and score 100% while doing no
better on new messages. That is **overfitting** (02.06): fitting the noise of a specific sample.
The defense is the dev/test split in the diagram above, plus never copying evaluation messages
into few-shot examples. `EVAL_SET` in `main.py` was written in different words from the
`FEW_SHOT` examples for this reason.

**What to record per variant.** Accuracy, number of unparseable replies, seconds per call, and
input and output tokens. Accuracy alone hides a variant that is 2 points better and 3 times
slower.

### Decomposition and prompt chaining

Some tasks are several tasks. "Read this ticket, classify it, pull out the order number, and
draft a reply" asks one prompt to do four things, and when the output is wrong you can't tell
which part failed. **Decomposition** splits the task into steps. **Prompt chaining** runs each
step as its own call, passing one step's checked output into the next step's prompt.

```mermaid
sequenceDiagram
    participant App
    participant LLM
    App->>LLM: classify ticket (labels + definitions)
    LLM-->>App: "returns"
    Note over App: validate label is one of six
    App->>LLM: extract order number (JSON schema, 04.04)
    LLM-->>App: {"order_id": "HP-207604"}
    Note over App: validate format with a regex
    App->>LLM: draft reply for a returns ticket about HP-207604
    LLM-->>App: reply text
```

*What to notice:* the application checks each intermediate result in ordinary code before the
next call uses it.

Chaining trades latency and tokens for control. Each step has a small prompt you can evaluate
on its own labeled set, and a failed check stops the chain early. Errors also compound: if
each of three steps is right 95% of the time independently, the chain is right
0.95 × 0.95 × 0.95 ≈ 85.7% of the time. So measure the whole chain end to end, not only each
step.

### Why it is designed this way

The alternatives to careful prompting are real, and each has a cost:

- **Fine-tuning** (Module 13) changes the model's weights on your labeled data. It can beat
  prompting on narrow tasks, but it needs hundreds to thousands of examples, a training
  pipeline, and a retrain when the base model changes. Prompting needs none of that, so teams
  usually start with prompts and fine-tune only when measured prompting stops improving.
- **Rule-based classifiers** (keyword lists, regular expressions) are fast and predictable,
  but "the box never showed up" contains no keyword for shipping. The model handles phrasing a
  keyword list would miss.
- **Trusting the model without a format** fails at the parser, as variant 1 showed. Forcing a
  format, either with instructions plus a parser (this lesson) or with structured outputs
  (04.04), is what turns model text into a value your code can branch on.

Measurement, not intuition, is the design principle because the model is a black box whose
behavior changes when the model or its version changes. A prompt is tuned to one model; the
evaluation set is what lets you re-tune it in an afternoon when the model is upgraded.

### Variants and related ideas

- **Dynamic few-shot selection.** Instead of fixed examples, pick the examples most similar to
  the incoming message (exercise 3 uses word overlap; Module 05 uses embeddings).
- **Self-consistency.** Sample several reasoning answers at temperature above 0 and take the
  majority label. It often improves accuracy at a multiple of the cost.
- **Reasoning models.** Some models are trained to produce reasoning tokens on their own, so
  "think step by step" adds less. They still bill for those tokens.
- **Role and system prompts** (04.02) set persistent instructions; the techniques here apply
  inside them.
- **Automatic prompt optimization** searches prompt variants against a metric. It is the same
  evaluation loop, run by a program, and it overfits the same way.

### Failure modes and limits

- **Prompt brittleness.** Small edits (reordering examples, changing one word in a definition)
  can move accuracy by several points. Recognize it by re-running a variant with trivial edits;
  if scores jump around, your set is too small to rank variants.
- **Example bias.** Models can lean toward the label of the last example or the most common
  label among the examples. Balance examples across labels and vary their order.
- **Reasoning that doesn't match the answer.** The reasoning sentence may argue for one label
  and the final line say another. Parse only the final line, and sample a few replies by hand.
- **Prompt length cost.** Every example and definition is sent on every call. Variant 3's
  prompt is about 12 times the size of variant 1's; at high volume that input cost matters
  (04.06).
- **When not to prompt-engineer further.** If accuracy plateaus on a large dev set after
  several careful changes, the next gain is usually better labels, a decomposition, a larger
  model, or fine-tuning, not more wording.

### Check your understanding

1. Variant 2's prompt is about 7 times longer than variant 1's, yet each call was about 4
   times faster. Why?

   <details><summary>Answer</summary>

   Latency is dominated by generated tokens, and each generated token needs its own forward
   pass. Variant 1 produced about 36 output tokens per reply; variant 2 produced about 2,
   because the format rule made a one-word label the likely continuation. Processing the
   longer prompt adds much less time than generating 34 extra tokens.

   </details>

2. Variant 3 scored 22/24 and variant 2 scored 21/24. Can you conclude variant 3 is better?

   <details><summary>Answer</summary>

   No. The difference is one message. The 95% Wilson intervals are about 74%–98% and
   69%–96%, which overlap almost completely. You would need a much larger labeled set to
   separate them.

   </details>

3. You added three rules to fix three failures on `EVAL_SET`, and accuracy rose to 100%. What
   is the risk, and how do you check for it?

   <details><summary>Answer</summary>

   The prompt may now fit those specific messages rather than the task (overfitting). Check
   on a held-out test set that you did not look at while tuning. If test accuracy didn't rise,
   the rules only memorized the dev set.

   </details>

4. In the mechanism terms of this lesson, why can a sentence of reasoning improve the final
   label?

   <details><summary>Answer</summary>

   The model does a fixed amount of computation per token. Reasoning tokens let it write down
   intermediate facts ("this is an exchange") that the final label token is then conditioned
   on. The answer gets more computation and more relevant context, at the cost of more output
   tokens and latency.

   </details>

5. A three-step prompt chain has steps that are 90%, 95%, and 98% accurate, independently.
   Roughly how accurate is the chain?

   <details><summary>Answer</summary>

   0.90 × 0.95 × 0.98 ≈ 0.838, so about 84%. Chains need end-to-end evaluation, because step
   accuracies multiply.

   </details>

### Techniques that matter most

1. **State the task, allowed outputs, and format explicitly.** Ambiguity is the main failure.
2. **Define the labels.** Category names alone are ambiguous ("returns" vs. "billing" for refunds).
3. **Show examples**, ideally similar to the input (exercise 3 picks them dynamically).
4. **Decompose** multi-part tasks into steps or separate calls, each with its own check.
5. **Ask for reasoning before the answer** when the task needs inference, and parse only the final line.

## Code Walkthrough

- `PROMPTS` holds `string.Template` objects with a `$text` placeholder. `$` placeholders don't clash with the JSON braces you'll use in later prompts.
- `parse_label()` prefers an explicit `Category: x` line, then falls back to the first label mentioned, and normalizes "product defect" to `product_defect`.
- `evaluate()` runs one variant over `EVAL_SET` and returns accuracy, seconds per call, and average output tokens from `reply.usage`.
- `EVAL_SET` messages were written for this lesson in different words from the dataset, so the scores reflect phrasing the prompt hasn't seen.

## Run It

```bash
uv run python modules/04-llm-apis/05-prompt-engineering/main.py
```

Output (captured in CI with `qwen2.5:1.5b`):

```text
[Step 2] Measure every variant on the same labeled set (temperature 0)
------------------------------------------------------------------------
  prompt                    accuracy  s / call  output tokens
  ------------------------  --------  --------  -------------
  1 zero-shot, bare         33%       1.27      36
  2 + label list and rules  88%       0.30      2
  3 + few-shot examples     92%       0.33      2
  4 + think step by step    100%      1.03      27
```

Your numbers will differ with the 3B default model or a cloud model; that is the point of
measuring.

## Experiment

1. Run with the course default `qwen2.5:3b` (or a cloud model). Which variant wins now? Does reasoning still help?
2. Remove the definition lines from variant 2 but keep the label list. How much accuracy is from the definitions?
3. Print every misclassified message for variant 3. Are the errors label confusions you'd make too?
4. Replace the fixed `FEW_SHOT` list with `pick_few_shot` (exercise 3) drawing from the 500 dataset tickets.

## Exercises

Open `exercises.py`.

1. **Easy:** `render(template, **values)`: catch missing *and* unused placeholders.
2. **Medium:** `parse_choice(reply, choices)`: robust label extraction with whole-word matching.
3. **Hard:** `pick_few_shot(pool, per_label, query)`: dynamic example selection by word overlap. Module 05 replaces word overlap with embedding similarity.

```bash
uv run pytest modules/04-llm-apis/05-prompt-engineering --target=exercises
```

## Common Pitfalls

- **Judging a prompt on three hand-picked examples.** Use a fixed, labeled set.
- **Changing several things at once.** You won't know what helped.
- **Ignoring parsing failures.** Count unparseable replies separately from wrong answers.
- **Assuming a prompt transfers across models.** Re-measure on every model change.
- **Few-shot examples that leak test items.** Examples must not come from the evaluation set.
- **Tuning and reporting on the same set.** Score the final prompt once on a held-out test set; the dev-set score is optimistic.
- **Declaring a winner inside the noise.** On 24 examples, one message is about 4 points. Compute an interval before you celebrate.
- **Loose fallback parsing.** "First label mentioned" can pick a label the model was arguing *against*. Prefer an explicit answer line or structured output (04.04).

## Industry Reality Check

- **Established:** clear instructions, label definitions, output formats, and few-shot examples, evaluated on labeled data.
- **Emerging:** automatic prompt optimization (tools that search prompt variants against a metric), and reasoning models that need less explicit "think step by step".
- **Likely hype:** magic phrases ("you are a world-class expert", tipping the model). Effects are small, inconsistent across models, and should be measured like anything else.

## Key Takeaways

- Treat prompts like code under test: one change at a time, measured on fixed labeled data.
- Label definitions plus a strict output format took accuracy from 33% to 88% and cut latency four-fold.
- Few-shot examples help most where categories overlap.
- Step-by-step reasoning reached 100% here, at 3× the latency and many more tokens.
- Small evaluation sets give wide error bars; scale them up before shipping.

## Go Deeper

- 📄 **Language Models are Few-Shot Learners**, Brown et al., 2020 (Advanced). The GPT-3 paper that established few-shot prompting. [arxiv.org](https://arxiv.org/abs/2005.14165)
- 📄 **Chain-of-Thought Prompting Elicits Reasoning in Large Language Models**, Wei et al., 2022 (Intermediate). The original measured case for reasoning before answering. [arxiv.org](https://arxiv.org/abs/2201.11903)
- 🛠 **Prompt engineering overview**, Anthropic documentation (Beginner). A practical, ordered list of techniques. [docs.anthropic.com](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview)
- 📄 **Prompt Engineering Guide**, DAIR.AI (Beginner). A broad catalog of prompting techniques with examples. [promptingguide.ai](https://www.promptingguide.ai/)

## Next

[04.06 — Cost, Latency, Rate Limits, Retries, and Caching](../06-cost-latency-retries-caching/README.md)
