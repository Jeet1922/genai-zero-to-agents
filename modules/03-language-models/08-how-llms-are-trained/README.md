# 03.08 — How Modern LLMs Are Trained
> Prerequisites: [03.07](../07-sampling/README.md) | Time: 1 h | Requires: local
> Library versions: Python 3.12 standard library only (conceptual lesson)

## Learning Objectives

You will be able to:

1. Describe the stages that turn a Transformer into a chat assistant: pretraining, supervised fine-tuning, and preference tuning.
2. State the loss each stage minimizes, and compute it on small examples.
3. Explain RLHF (a reward model plus reinforcement learning) and DPO, and how they differ.
4. Explain what "reasoning models" add, and why spending more compute at answer time raises accuracy.
5. Use this picture to reason about model behavior: knowledge cutoffs, sycophancy, and refusals.

## Connecting to What You Know

Think of it as a build pipeline with three stages. **Pretraining** compiles a general-purpose
artifact from a huge source tree (trillions of tokens of text). **Supervised fine-tuning** is
configuration: thousands of example conversations teach the output format and behavior.
**Preference tuning** is acceptance testing turned into a training signal: people (or models)
compare two outputs, and the model is adjusted toward the preferred one. Each stage starts from
the previous stage's weights.

## The Big Idea (Plain English)

First, the model reads an enormous library and learns to predict the next word: it becomes
well-read but has no manners. Then it studies example conversations and learns to answer
questions like an assistant. Finally, people repeatedly say "this answer is better than that
one", and the model is nudged toward the answers people prefer. Reasoning models are also
trained to work through problems step by step before answering.

## Where You've Seen This

Every chat model you'll call in Module 04 went through these stages. Behaviors you'll notice
trace back to them: a **knowledge cutoff** (pretraining data stops at a date), a consistent
**chat format** (SFT), politeness, refusals, and sometimes excessive agreement or
**sycophancy** (preference tuning rewards answers people like, which isn't always the same as
answers that are right).

## How It Actually Works

```mermaid
flowchart LR
    D1["web, books, code<br/>trillions of tokens"] --> PT["Pretraining<br/>next-token loss"]
    PT --> BASE["base model<br/>(continues text)"]
    D2["~10k-1M curated<br/>conversations"] --> SFT["Supervised fine-tuning<br/>same loss, assistant tokens only"]
    BASE --> SFT
    SFT --> INST["instruct model"]
    D3["preference pairs<br/>chosen vs. rejected"] --> PREF["RLHF (reward model + RL)<br/>or DPO"]
    INST --> PREF
    PREF --> CHAT["chat assistant"]
    D4["checkable problems<br/>math, code"] --> RL["RL on reasoning<br/>(reasoning models)"]
    CHAT -.-> RL
```

*What to notice:* stage 1 uses by far the most data and compute. The later stages are
comparatively small but decide how the model behaves.

### 1. Pretraining

Minimize the average −log P(actual next token) over the corpus, the same cross-entropy as
03.03 and 03.05. In step 1, the surprising token "sixty" costs 3.00 while the predictable
"days" costs 0.03. To push this loss down across the internet, a model has to internalize
grammar, facts, styles, and patterns of reasoning. The result is a **base model**: give it the
start of a document and it continues it, but it doesn't follow instructions.

### 2. Supervised fine-tuning (SFT)

Same loss, on curated conversations formatted with the chat template (03.06), with the loss
**masked** so only the assistant's tokens count. The model learns to produce answers, not to
predict users' questions. This is the stage you can reproduce yourself with LoRA in Module 13.

### 3a. RLHF: reward model + reinforcement learning

People compare two answers to the same prompt. A **reward model** (usually the LLM with a
score head) learns to rate answers so that preferred ones score higher, using the
Bradley-Terry loss:

loss = −ln σ(r_chosen − r_rejected)

When the reward model already prefers the chosen answer by 3 points, the loss is 0.049. When it
prefers the wrong one by 1.2, the loss is 1.463. Then a reinforcement-learning algorithm (PPO
is the classic choice) adjusts the LLM to produce high-reward answers, with a penalty for
drifting too far from the SFT model.

### 3b. DPO: direct preference optimization

DPO skips the separate reward model and RL loop. It increases the probability of chosen
answers and decreases rejected ones, relative to a frozen reference copy:

margin = β·[(log π(chosen) − log π_ref(chosen)) − (log π(rejected) − log π_ref(rejected))]
loss = −ln σ(margin)

Before training the margin is 0 and the loss is ln 2 = 0.693. After the model raises the
chosen answer by 4 nats and lowers the rejected one by 6, the margin is 0.1 × 10 = 1.0 and the
loss falls to 0.313. β controls how far the model may move from the reference. DPO is simpler
and cheaper than PPO-based RLHF and is widely used for open models. RLAIF uses an AI model
instead of people to produce the preference labels.

### 4. Reasoning models

Reasoning models are trained, largely with reinforcement learning on problems whose answers can
be checked automatically (math, code, logic), to produce a long chain of intermediate steps
before the final answer. They trade extra output tokens (latency and cost) for accuracy on
multi-step problems. Step 5 shows the statistics behind one form of "test-time compute": if
one attempt is right 60% of the time, a majority vote over 25 independent attempts is right
84.6% of the time. Voting also amplifies a model that's usually *wrong* (tested in
`test_lesson.py`): extra compute helps only when the model is right more often than not.

## Code Walkthrough

The script is standard-library only, so each stage is just its formula:

- Step 1 turns per-token probabilities into cross-entropy and perplexity.
- Step 2 prints a training record in the common `{"messages": [...]}` JSON format and the loss mask over its tokens.
- Steps 3–4 compute the reward-model and DPO losses for concrete numbers. Exercises 2 and 3 make them numerically stable.
- `majority_vote_accuracy()` sums binomial probabilities: P(more than half of n attempts are right).

## Run It

```bash
uv run python modules/03-language-models/08-how-llms-are-trained/main.py
```

Output (captured in CI; trimmed):

```text
[Step 1] Stage 1, pretraining: predict the next token on trillions of tokens
------------------------------------------------------------------------
  next token  P(token)  loss = -ln P
  ----------  --------  ------------
  items       0.08      2.53
  can         0.41      0.89
  be          0.93      0.07
  returned    0.36      1.02
  within      0.62      0.48
  sixty       0.05      3.00
  days        0.97      0.03
  mean loss (cross-entropy)    1.145  ->  perplexity 3.1

[Step 3] Stage 3a, reward model (RLHF): learn which of two answers people prefer
------------------------------------------------------------------------
  r(chosen)  r(rejected)  P(chosen preferred)  loss
  ---------  -----------  -------------------  -----
  2.0        -1.0         0.95                 0.049
  0.5        0.3          0.55                 0.598
  -0.4       0.8          0.23                 1.463

[Step 4] Stage 3b, DPO: skip the reward model, learn from preferences directly
------------------------------------------------------------------------
                    chosen vs ref  rejected vs ref  margin  DPO loss
  ----------------  -------------  ---------------  ------  --------
  before training   +0             +0               +0.00   0.693
  after some steps  +4             -6               +1.00   0.313

[Step 5] Reasoning models: spend more compute at answer time
------------------------------------------------------------------------
  reasoning paths sampled  accuracy with majority vote
  -----------------------  ---------------------------
  1                        0.600
  3                        0.648
  5                        0.683
  11                       0.753
  25                       0.846
```

## Experiment

1. Change β in step 4 from 0.1 to 0.5. How does the "after some steps" loss change? What does a larger β encourage?
2. In step 5, set the single-attempt accuracy to 0.45. What happens with more paths?
3. Ask 03.06's base-vs-instruct question: load `HuggingFaceTB/SmolLM2-135M` (the base model) and give it the same chat. How does it respond without SFT?
4. Write two answers to "Can I return a used tent?", one helpful and one sycophantic ("Of course, anything for you!"). Which would a preference-trained model favor, and why could that be a problem?

## Exercises

Open `exercises.py`.

1. **Easy:** `masked_mean_loss(token_losses, mask)`: the SFT loss.
2. **Medium:** `preference_loss(r_chosen, r_rejected)`, stable for large margins.
3. **Hard:** `dpo_loss(...)` from total log-probabilities.

```bash
uv run pytest modules/03-language-models/08-how-llms-are-trained --target=exercises
```

## Common Pitfalls

- **Expecting a base model to chat.** Base models continue text. Use instruct or chat variants.
- **Assuming the model knows recent events.** Pretraining data has a cutoff. Retrieval (Module 06) or tools (Module 07) supply fresh facts.
- **Reading politeness or confidence as correctness.** Preference tuning optimizes for answers people like.
- **Assuming fine-tuning teaches facts reliably.** SFT mostly teaches behavior and format. For knowledge, prefer RAG (13.01).

## Industry Reality Check

- **Established:** pretraining → SFT → preference tuning is the standard recipe. DPO and its variants are common for open models.
- **Emerging:** reasoning models trained with RL on verifiable rewards, synthetic training data generated by other models, and AI feedback (RLAIF) replacing much human labeling.
- **Likely hype:** "the model is thinking like a person" when it reasons. The intermediate text measurably helps accuracy, but it isn't a faithful window into how the answer was computed.

## Key Takeaways

- Pretraining minimizes next-token cross-entropy on trillions of tokens and produces a base model.
- SFT uses the same loss on curated conversations, counted only on assistant tokens, to teach instruction-following.
- RLHF trains a reward model on preference pairs, then optimizes the LLM against it. DPO learns from the pairs directly.
- Reasoning models spend extra tokens at answer time, which helps when the model is usually right.
- Knowledge cutoffs, sycophancy, and the chat format all follow from how training works.

## Go Deeper

- 🎥 **Deep Dive into LLMs like ChatGPT**, Andrej Karpathy (Beginner). A 3.5-hour tour of every stage in this lesson, from data to RL. [youtube.com](https://www.youtube.com/watch?v=7xTGNNLPyMI)
- 📄 **Training language models to follow instructions with human feedback (InstructGPT)**, Ouyang et al., 2022 (Advanced). The paper that defined the SFT + RLHF recipe. [arxiv.org](https://arxiv.org/abs/2203.02155)
- 📄 **Direct Preference Optimization**, Rafailov et al., 2023 (Advanced). The DPO derivation and results. [arxiv.org](https://arxiv.org/abs/2305.18290)
- 📘 **Reinforcement Learning from Human Feedback**, Nathan Lambert (Intermediate). A free online book on preference tuning. [rlhfbook.com](https://rlhfbook.com/)

## Next

[04.01 — Chat Completions Through One Provider Abstraction](../../04-llm-apis/01-chat-completions/README.md)
