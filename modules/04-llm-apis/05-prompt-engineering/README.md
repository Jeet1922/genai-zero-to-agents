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

## The Big Idea (Plain English)

Giving instructions to a capable new hire: "sort these" gets mixed results. "Sort these into
these six bins, here's what goes in each bin" works better. Showing a couple of already-sorted
examples works better still. Asking them to say why before deciding sometimes helps and always
takes longer. You find out which works by checking their work on letters you've already sorted.

## Where You've Seen This

Teams building LLM features iterate on prompts against labeled examples before shipping, and
keep those examples as regression tests when they upgrade models. Prompt templates live in
version control next to code. Few-shot example selection by similarity powers many production
classifiers and extractors.

## How It Actually Works

### The four variants

| Variant | Adds |
|---|---|
| 1 zero-shot, bare | "What category is this customer message?" |
| 2 + label list and rules | allowed labels, a one-line definition per label, and "reply with only the category name" |
| 3 + few-shot examples | six labeled examples, one per category |
| 4 + think step by step | "write one sentence of reasoning, then `Category: <name>`" |

### Measured (24 new-phrasing messages, `qwen2.5:1.5b`, temperature 0)

| prompt | accuracy | s / call | output tokens |
|---|---|---|---|
| 1 zero-shot, bare | 33% | 1.27 | 36 |
| 2 + label list and rules | 88% | 0.30 | 2 |
| 3 + few-shot examples | 92% | 0.33 | 2 |
| 4 + think step by step | 100% | 1.03 | 27 |

- **Definitions and a strict output format** gave the biggest jump (33% → 88%), and *cut* latency four-fold, because the model answered in 2 tokens instead of a paragraph.
- **Few-shot** added a little (88% → 92%).
- **Reasoning** reached 100% on this set, at more than three times the latency and about 13× the output tokens of variant 3. Whether that trade is worth it depends on what an error costs.
- **24 examples is a smoke test.** The 95% confidence interval on 22/24 correct spans roughly 75–98%. Use hundreds of examples to decide between close variants (06.07, 12.01).

```mermaid
flowchart LR
    D[labeled set] --> V1[variant 1] & V2[variant 2] & V3[variant 3] & V4[variant 4]
    V1 & V2 & V3 & V4 --> P[parse label]
    P --> S["score: accuracy, latency, tokens"]
    S --> K{keep the best<br/>trade-off}
```

*What to notice:* the parser is part of the system. Variant 1 lost points partly because its
free-form answers couldn't be mapped to a label.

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
