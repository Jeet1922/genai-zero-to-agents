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

Two more parallels help. The SFT **loss mask** is like measuring test coverage only on your own
code and excluding vendored dependencies: the user's text is in the input, but it does not
count toward the score. And a **reward model** is a learned linter: it cannot prove an answer is
right, but it scores answers the way past reviewers would have, and anything you optimize
against it hard enough will start to game it, just as code written to satisfy a linter metric
can get worse.

## The Big Idea (Plain English)

First, the model reads an enormous library and learns to predict the next word: it becomes
well-read but has no manners. Then it studies example conversations and learns to answer
questions like an assistant. Finally, people repeatedly say "this answer is better than that
one", and the model is nudged toward the answers people prefer. Reasoning models are also
trained to work through problems step by step before answering.

Follow one apprentice chef through the same path. First they read every cookbook, menu, and
food blog ever written, and get very good at guessing how any recipe continues; they cannot yet
run a service. Then they spend a few weeks on the line copying the head chef's plates in the
house format: this is the fine-tuning on example conversations. Then diners taste two versions
of a dish and point at the one they like more, thousands of times, and the apprentice drifts
toward what wins. Finally, for dishes with an objective test (the thermometer reads 63 °C, the
soufflé rises), the apprentice practises on their own, keeping whatever habits pass the test.

The analogy breaks down in three places. The model does not read with understanding; its
weights are adjusted so that the next token becomes more predictable, and no single book is
stored as such. Diners reward what they like, which is not always what is correct, so the
model learns to please. And the apprentice can take notes and look things up; the model cannot.
Everything it learned is in its weights, frozen at the end of training.

## Where You've Seen This

Every chat model you'll call in Module 04 went through these stages. Behaviors you'll notice
trace back to them: a **knowledge cutoff** (pretraining data stops at a date), a consistent
**chat format** (SFT), politeness, refusals, and sometimes excessive agreement or
**sycophancy** (preference tuning rewards answers people like, which isn't always the same as
answers that are right).

## How It Actually Works

### The problem

03.05 trained a Transformer on next-character prediction and got a model that recites its
training text. Scale that up to the whole internet and you get a model that knows a great deal
but still only continues documents. Give such a model "What is your returns policy?" and it may
continue with three more customer questions, because on the web a question is often followed by
more questions. It has knowledge but not behavior: it does not know it is supposed to answer, in
what format, how politely, or when to refuse. Each training stage after pretraining fixes one
part of that gap, and each one leaves traces you will see when you call models in Module 04.

### Intuition, built step by step

1. **Learn the language and the world** by predicting the next token on a huge amount of text.
   This is the expensive stage. The output is a **base model**.
2. **Learn the job** by continuing the same training on example conversations, so that the most
   likely continuation of a user question becomes an assistant answer. This is **supervised
   fine-tuning (SFT)**, and the output is an instruct model.
3. **Learn what people prefer.** Writing perfect example answers is slow, but judging which of
   two answers is better is fast. Collect many such judgments and push the model toward the
   preferred answers. This is **preference tuning**: RLHF or DPO.
4. **Learn to work through problems.** On tasks where a program can check the answer (math,
   code), let the model try, reward the correct attempts, and repeat. This produces
   **reasoning models** that write out intermediate steps before answering.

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

#### Data and scale

Pretraining data is a mix of web pages, books, code, scientific papers, and other text, heavily
filtered: duplicates removed, spam and low-quality pages dropped, and some personal data
scrubbed. Modern open models are pretrained on roughly 1 to 15 trillion tokens or more
(approximate; it varies widely by model). At roughly 100,000 tokens per book, one trillion tokens is on the
order of ten million books.

A useful rule of thumb for the compute needed, in floating-point operations (FLOPs):

C ≈ 6 × N × D

- N is the number of parameters, D the number of training tokens.
- The 6 comes from about 2 operations per parameter per token for the forward pass (one
  multiply and one add) and about 4 for the backward pass, which costs roughly twice as much.

Worked example for a hypothetical 7-billion-parameter model on 2 trillion tokens:
C ≈ 6 × 7×10⁹ × 2×10¹² = 8.4×10²² operations. Suppose one accelerator delivers 4×10¹⁴ useful
operations per second. One accelerator would need 8.4×10²² ÷ 4×10¹⁴ = 2.1×10⁸ seconds, about
2,430 days. A cluster of 1,000 accelerators needs about 2.4 days, if everything goes well. This
is why pretraining is done by a small number of well-funded labs, and why you start from their
checkpoints (03.06).

Research on how to split a fixed compute budget found that, for the best model per unit of
training compute, the number of training tokens should grow in proportion to the parameters,
roughly 20 tokens per parameter. Many current models train on far more tokens than that,
because a smaller model trained longer is cheaper to run afterwards.

#### The objective: cross-entropy

For a training text of tokens t₁ … t_N:

L = −(1/N) × Σᵢ ln P_θ(tᵢ | t₁ … tᵢ₋₁)

- P_θ(tᵢ | t₁ … tᵢ₋₁) is the probability that the model, with weights θ, gives to the actual
  next token tᵢ after seeing all the tokens before it. It is one entry of the softmax output.
- ln is the natural logarithm. −ln P is 0 when P = 1 and grows without limit as P → 0, so the
  model pays a lot for being confidently wrong.
- The average over all positions is the **cross-entropy loss**. Thanks to the causal mask
  (03.05), one forward pass computes every term.
- **Perplexity** = exp(L). It reads as "the model was as unsure as if it were choosing among
  this many equally likely tokens".

Worked example from Step 1 of the run, for "Unused items can be returned within sixty days":

| next token | P(token) | −ln P |
|---|---|---|
| items | 0.08 | 2.53 |
| can | 0.41 | 0.89 |
| be | 0.93 | 0.07 |
| returned | 0.36 | 1.02 |
| within | 0.62 | 0.48 |
| sixty | 0.05 | 3.00 |
| days | 0.97 | 0.03 |

The losses add up to 8.02; divided by 7 tokens, the mean is 1.145, and exp(1.145) gives a
perplexity of 3.1. The surprising "sixty" (a policy detail the model could not know) costs about a
hundred times more than "days" after "sixty". Training moves the weights to lower the cost of
tokens like "be" and "days" that are predictable from context, across billions of documents.

Where do these probabilities come from? From softmax over the logits (03.07). If the model's
logits for three candidates are [2.0, 1.0, 0.1], the exp values are 7.389, 2.718, and 1.105,
summing to 11.213. If the actual next token is the first, P = 7.389 / 11.213 = 0.659 and the
loss is −ln 0.659 = 0.417. If it is the third, P = 0.099 and the loss is 2.317. An untrained
model guesses uniformly, so its loss starts near ln V; for a 49,152-token vocabulary that is
ln 49,152 ≈ 10.80 (03.05 saw the same thing with ln 49).

### 2. Supervised fine-tuning (SFT)

**Data.** Roughly 10 thousand to a million conversations: a user message (often with a system
prompt) and a high-quality assistant reply, written by people, generated by stronger models and
filtered, or both. They cover the behaviors you want: answering, formatting, using tools,
refusing harmful requests. Each is rendered with the chat template (03.06), as in Step 2's
`{"messages": [...]}` record.

**Loss masking.** Same loss, on curated conversations formatted with the chat template (03.06),
with the loss **masked** so only the assistant's tokens count. The model learns to produce
answers, not to predict users' questions. This is the stage you can reproduce yourself with
LoRA in Module 13.

Precisely, with a per-token loss ℓᵢ = −ln P(tᵢ | earlier tokens) and a mask mᵢ that is 1 for
assistant tokens and 0 for everything else:

L_SFT = (Σᵢ mᵢ × ℓᵢ) / (Σᵢ mᵢ)

Worked example: four user tokens with losses [2.1, 1.7, 0.9, 2.4] and four assistant tokens
with losses [0.8, 0.3, 1.1, 0.2].

- Masked (SFT): (0.8 + 0.3 + 1.1 + 0.2) / 4 = 2.4 / 4 = 0.60.
- Unmasked: (2.1 + 1.7 + 0.9 + 2.4 + 0.8 + 0.3 + 1.1 + 0.2) / 8 = 9.5 / 8 = 1.19.

The user tokens are hard to predict (users are unpredictable), so without the mask most of the
training signal would go into imitating users. With the mask, all of it goes into the answers.
In `main.py` the mask is nine zeros (the user turn and the `<assistant>` marker) followed by
ones for the reply.

SFT teaches format and behavior well. It is less good at teaching new facts: a fact seen in a
few thousand examples is learned weakly and may come back distorted.

### 3a. RLHF, part 1: the reward model

**Reinforcement learning from human feedback (RLHF)** has two parts. First, people see a
prompt and two model answers and pick the better one. Collect many such **preference pairs**
(roughly tens of thousands to millions; approximate). Then train a **reward model**: usually a
copy of the LLM whose output head is replaced by a single number, the score r for a
(prompt, answer) pair.

How do you turn "A is better than B" into a loss? The **Bradley-Terry model**, the same idea
behind chess ratings, assumes every answer has a hidden score, and that the chance one beats
another depends only on the gap:

P(chosen preferred over rejected) = σ(r_chosen − r_rejected)

- σ(x) = 1 / (1 + e^(−x)) is the **sigmoid**: it maps any number to a probability between 0
  and 1, with σ(0) = 0.5.
- A gap of 0 means a coin flip. A large positive gap means the chosen answer almost surely wins.

Training maximizes the probability of the choices people actually made, which means
minimizing:

loss = −ln σ(r_chosen − r_rejected)

Worked example with Step 3's numbers:

| r(chosen) | r(rejected) | gap | σ(gap) | loss | 1 − σ(gap) |
|---|---|---|---|---|---|
| 2.0 | −1.0 | 3.0 | 0.95 | 0.049 | 0.05 |
| 0.5 | 0.3 | 0.2 | 0.55 | 0.598 | 0.45 |
| −0.4 | 0.8 | −1.2 | 0.23 | 1.463 | 0.77 |

The last column is the size of the gradient of the loss with respect to the gap. A pair the
model already ranks correctly by a wide margin barely changes the weights (0.05). A pair it
ranks the wrong way gets the largest update (0.77). Note that only the gap matters: adding 10
to both scores changes nothing. Reward values have no absolute meaning, only differences do.

### 3b. RLHF, part 2: optimizing against the reward (PPO, intuitively)

Now the LLM, called the **policy** in reinforcement-learning language, generates answers to
prompts, the reward model scores them, and the policy is updated so that high-scoring answers
become more likely. The classic algorithm is **PPO** (proximal policy optimization), which
limits how much the policy can change in one update.

The quantity being maximized for each sampled answer is:

objective = reward − β × KL

- reward is the reward model's score for the answer.
- KL (Kullback-Leibler divergence) measures how far the policy has moved from the frozen SFT
  model, the **reference**. For one answer it is estimated as the sum over its tokens of
  (log P_policy(token) − log P_reference(token)).
- β (beta) sets how expensive drifting is.

Why the penalty? The reward model is an imperfect proxy for human judgment. Without the
penalty, the policy finds answers that score high but are bad, such as very long answers or
flattering phrasing the reward model happens to like. This is **reward hacking**.

Worked example: answer A has reward 2.0 but has drifted a lot (KL = 5); answer B has reward 1.6
and stays close to the reference (KL = 1).

| β | A: 2.0 − β × 5 | B: 1.6 − β × 1 | preferred |
|---|---|---|---|
| 0.1 | 1.5 | 1.5 | tie |
| 0.2 | 1.0 | 1.4 | B |

A larger β makes the policy prefer answers close to what the SFT model would already say. PPO
needs several models in memory at once (the policy, the reference, the reward model, and
usually a value model that predicts expected reward), which makes it expensive and fiddly.

### 3c. DPO: direct preference optimization

DPO skips the separate reward model and RL loop. It increases the probability of chosen
answers and decreases rejected ones, relative to a frozen reference copy:

margin = β·[(log π(chosen) − log π_ref(chosen)) − (log π(rejected) − log π_ref(rejected))]
loss = −ln σ(margin)

Every symbol:

- π(y) is the probability the model being trained gives to a whole answer y for the prompt.
  Its log is the sum of the log-probabilities of the answer's tokens, so it is a large negative
  number such as −42.
- π_ref(y) is the same for the frozen reference model, usually the SFT model.
- log π(chosen) − log π_ref(chosen) says how much more likely the model has made the chosen
  answer since training began (in **nats**, the unit of natural logarithms).
- β (typically around 0.1) scales the margin and, like β in PPO, controls how far the model
  may move from the reference.
- σ and −ln σ are exactly the Bradley-Terry pieces from 3a.

Where it comes from, intuitively: researchers showed that the best policy for "reward minus
β × KL" has a closed form, and that you can rearrange it to express the reward in terms of the
policy: reward = β × log(π / π_ref), plus a term that depends only on the prompt. Substitute
that into the Bradley-Terry loss for a pair; the prompt-only term is the same for both answers
and cancels in the difference. What remains is the DPO loss. The model's own log-probability
ratio plays the role of the reward model, so you train on preference pairs with an ordinary
supervised loop.

Worked example with Step 4's numbers (β = 0.1):

| | log π(chosen) | log π_ref(chosen) | log π(rejected) | log π_ref(rejected) |
|---|---|---|---|---|
| before training | −42 | −42 | −40 | −40 |
| after some steps | −38 | −42 | −46 | −40 |

- Before training the model equals the reference, both differences are 0, the margin is 0,
  and the loss is −ln σ(0) = −ln 0.5 = ln 2 = 0.693.
- After some steps the chosen answer is up by −38 − (−42) = +4 and the rejected one is down by
  −46 − (−40) = −6. Margin = 0.1 × (4 − (−6)) = 0.1 × 10 = 1.0. σ(1.0) = 0.731, so the loss
  is −ln 0.731 = 0.313.

Notice that the rejected answer was more likely than the chosen one to begin with (−40 vs.
−42). DPO does not care: it only measures movement relative to the reference. DPO is simpler
and cheaper than PPO-based RLHF and is widely used for open models.

### RLAIF: AI feedback

**RLAIF** (reinforcement learning from AI feedback) uses an AI model instead of people to
produce the preference labels. A strong model is given a written list of principles (for
example "prefer answers that are honest and that cite the policy") and asked which of two
answers follows them better. It is much cheaper and faster than human labeling, and the
principles are explicit and reviewable. The risk is that the labeling model's own blind spots
and biases are copied into the trained model.

### 4. Reasoning models: RL on verifiable rewards

Reasoning models are trained, largely with reinforcement learning on problems whose answers can
be checked automatically (math, code, logic), to produce a long chain of intermediate steps
before the final answer. They trade extra output tokens (latency and cost) for accuracy on
multi-step problems.

A **verifiable reward** comes from a program, not a learned model: 1 if the final answer matches
the known solution or the code passes its tests, 0 otherwise. That removes most of the reward
model's guesswork. A common recipe samples a group of attempts per problem and compares each
attempt with the group average. Worked example: 8 attempts, 3 correct, rewards
[1, 0, 0, 1, 0, 1, 0, 0]. The average is 3 / 8 = 0.375. Each correct attempt gets an
**advantage** of 1 − 0.375 = +0.625 (make its tokens more likely), each wrong one
0 − 0.375 = −0.375 (make them less likely). Over many problems, whatever habits lead to
correct answers, such as checking intermediate results or trying another approach after a
dead end, become more frequent. The model is never shown how to reason; longer step-by-step
outputs emerge because they get rewarded.

### Test-time compute: majority voting

**Test-time compute** means spending more computation when answering, not when training: longer
reasoning, or several independent attempts. Step 5 shows the statistics behind one form of it:
if one attempt is right 60% of the time, a majority vote over 25 independent attempts is right
84.6% of the time.

The formula: with n attempts (n odd), each independently right with probability p, the vote is
right when more than half are right:

P(majority right) = Σ over k from (n+1)/2 to n of C(n, k) × p^k × (1 − p)^(n−k)

- k is the number of right attempts, and C(n, k) is the number of ways to choose which k of
  the n attempts are right.
- p^k × (1 − p)^(n−k) is the probability of one specific arrangement with k right and n − k
  wrong.

Worked by hand for n = 3 and p = 0.6:

| k right | C(3, k) | p^k × (1 − p)^(3−k) | product |
|---|---|---|---|
| 2 | 3 | 0.6² × 0.4 = 0.144 | 0.432 |
| 3 | 1 | 0.6³ = 0.216 | 0.216 |
| **total** | | | **0.648** |

That matches Step 5's 0.648 for 3 paths. Voting also amplifies a model that's usually *wrong*
(tested in `test_lesson.py`): extra compute helps only when the model is right more often than
not. For p = 0.4 and n = 3, the same table gives 3 × 0.16 × 0.6 + 0.064 = 0.352, worse than a
single attempt.

### Why it is designed this way

- **Why pretrain on raw text first?** Unlabeled text is abundant, and every token is a free
  training example. No other source gives trillions of graded predictions.
- **Why SFT before preferences?** Preference tuning compares answers the model already
  produces. A base model's answers are not answers yet, so there is little to compare.
- **Why preferences instead of more SFT?** Writing an excellent reply takes minutes; picking
  the better of two takes seconds, and people judge more consistently than they write. SFT
  also caps the model at the quality of its demonstrations.
- **Why DPO is popular:** one model to train plus one frozen copy, a supervised loop, and no
  sampling during training. PPO can extract more from a good reward model but is harder to
  run.
- **Why verifiable rewards for reasoning:** a checker cannot be flattered and does not drift,
  so RL can run much longer before the model finds ways to game it.

### Variants and related ideas

- **Continued pretraining**: more next-token training on domain text (legal, medical) before
  SFT.
- **Distillation**: train a small model on a large model's outputs or probabilities. Many small
  open models are built this way.
- **Synthetic data**: SFT and preference data generated by models and filtered by checks or
  other models.
- **Parameter-efficient fine-tuning** such as LoRA trains a small add-on instead of all weights
  (Module 13).
- **DPO variants** change the loss shape or drop the reference model; the core idea, learning
  from pairs without an RL loop, stays the same.

### Failure modes and limits

- **Knowledge cutoff**: the model knows nothing after its pretraining data ends.
- **Hallucination**: pretraining rewards plausible continuations, and nothing in the loss
  rewards saying "I don't know". Fluent wrong answers follow.
- **Sycophancy**: people tend to prefer answers that agree with them, so preference tuning can
  teach agreement over accuracy.
- **Reward hacking**: if longer answers win more comparisons, preference-tuned models get
  verbose. If tests are weak, code models learn to special-case the tests.
- **Over-refusal**: training against harmful outputs can also make the model refuse harmless
  requests that look similar.
- **Less diverse output**: preference tuning concentrates probability on preferred styles, so
  repeated samples look more alike than a base model's.
- **Correlated errors**: majority voting assumes independent attempts. Samples from the same
  model share the same misconceptions, so real gains are usually smaller than the binomial
  formula predicts.

### Check your understanding

1. A model gives the actual next tokens probabilities 0.5, 0.25, and 0.125. What are the mean
   cross-entropy loss and the perplexity?

<details><summary>Answer</summary>

Losses: −ln 0.5 = 0.693, −ln 0.25 = 1.386, −ln 0.125 = 2.079. Mean = 4.158 / 3 = 1.386.
Perplexity = exp(1.386) = 4.0: as unsure as choosing among 4 equally likely tokens.

</details>

2. In an SFT example, the assistant tokens have losses [0.4, 0.6, 1.0] and the user tokens
   [3.0, 2.0]. What is the SFT loss?

<details><summary>Answer</summary>

Only assistant tokens count: (0.4 + 0.6 + 1.0) / 3 = 2.0 / 3 ≈ 0.667. The user tokens are
masked out.

</details>

3. A reward model scores the chosen answer 1.0 and the rejected answer 1.0. What are
   P(chosen preferred) and the loss? What happens if you add 5 to both scores?

<details><summary>Answer</summary>

The gap is 0, so P = σ(0) = 0.5 and the loss is ln 2 ≈ 0.693. Adding 5 to both leaves the gap
at 0, so nothing changes. Only differences between rewards matter.

</details>

4. In DPO with β = 0.1, the chosen answer's log-probability rose by 2 and the rejected answer's
   rose by 1, both relative to the reference. What is the margin, and is the loss below or
   above 0.693?

<details><summary>Answer</summary>

Margin = 0.1 × (2 − 1) = 0.1. A positive margin gives σ(0.1) > 0.5, so the loss is below
0.693 (it is about 0.644). Both answers became more likely, but the chosen one more so, which
is all DPO measures.

</details>

5. A single attempt is right with p = 0.7. What is the accuracy of a majority vote over 3
   independent attempts?

<details><summary>Answer</summary>

0.7³ + 3 × 0.7² × 0.3 = 0.343 + 0.441 = 0.784.

</details>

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
- **Forgetting the loss mask when you fine-tune.** Training on the full conversation teaches the model to write user turns too, and it may start inventing the user's next message.
- **Trusting the binomial curve for voting.** Attempts from one model are correlated, so measure majority-vote accuracy on your own task before paying for many samples.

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
