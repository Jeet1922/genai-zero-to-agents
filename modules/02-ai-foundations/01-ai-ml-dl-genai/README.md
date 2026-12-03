# 02.01 — AI vs. ML vs. Deep Learning vs. Generative AI
> Prerequisites: [01.10](../../01-python-for-developers/10-numpy-and-pandas/README.md) | Time: 40 min | Requires: local
> Library versions: Python 3.12 standard library only

## Learning Objectives

You will be able to:

1. Define AI, machine learning, deep learning, and generative AI, and place them in one diagram.
2. Explain the core shift of machine learning: logic learned from examples instead of written by hand.
3. Build a rule-based and a learned classifier for the same task, and compare them on held-out data.
4. Say why both fail on unfamiliar phrasing, which is what later modules fix.

## Connecting to What You Know

Ordinary software is **rules written by people**: `if "refund" in text: route("returns")`.
Machine learning flips the dependency. You supply input/output examples and an algorithm
writes the decision logic (as numbers, called parameters). Think of it as generating the
`if` statements from test cases instead of writing them. Training is that generation step,
and the trained model is the compiled artifact you deploy.

Two more anchors you already have. First, the train/test split is the same discipline as
keeping a test suite separate from the code it tests: a model that is graded on the examples it
learned from is like code that is "verified" by the tests it was written to pass. Second, a
trained model behaves like a build artifact with a version: you produce it in a pipeline, store
it, deploy it, and roll it back. The difference is that its behavior comes from data, so
changing the data changes the artifact even if nobody touches the code.

## The Big Idea (Plain English)

To teach someone to sort mail, you can hand them a rulebook ("anything with 'invoice' goes to
Finance") or show them a thousand already-sorted letters and let them work out the patterns. The
rulebook breaks when a letter uses new words. The learner breaks too, but less often, and
improves when you show them more letters. Generative AI is a learner that read most of the
library and can **write** new letters, not just sort them.

Develop the mail room one step further. The new clerk who learns from examples doesn't memorize
each letter. They build impressions: "letters that mention 'charged' usually went to Billing,
and 'charged' appears in almost every Billing letter, but rarely elsewhere". When a new letter
arrives, they weigh every word they recognize against those impressions and pick the pile with
the most evidence. Their first week of watching is **training**. Every letter they sort
afterwards is **inference**. And the real test of whether they learned anything is a pile of
letters they have never seen, which is why you keep some sorted letters aside and don't show
them during training.

Deep learning, in this picture, is a clerk who also works out *which features of a letter to
look at* (the letterhead, the tone, the layout), instead of being told "count the words".
Generative AI is a clerk who has read so much mail that, given the first half of a letter, they
can write a plausible second half.

The analogy breaks down because a human clerk understands what words mean. Tell a person that
"billed me two times" means the same as "charged twice" and they get it instantly. The models in
this lesson have no notion of meaning at all. They count which exact words appeared with which
label. A word they never saw during training carries no information for them, however obvious
its meaning is to you. Step 4 measures exactly that limitation.

## Where You've Seen This

| Layer | Everyday product |
|---|---|
| Rules (classic AI) | email filters you set up yourself, tax software, fraud rules such as "flag orders over $5,000" |
| Machine learning | credit scoring, spam filters that learn, product recommendations, demand forecasting |
| Deep learning | photo tagging, speech-to-text, translation |
| Generative AI | chat assistants, code completion, image generators, support-reply drafting |

## How It Actually Works

### The problem

The task in `main.py` is to route a support ticket to one of six teams: account, billing,
product_defect, returns, shipping, or sizing. The obvious first version is a keyword table, the
`RULES` dictionary. It works on the course's tickets, because they were generated from templates
that use the same words over and over. Then real customers write "You billed me two times for
one jacket". The rule for billing looks for `charged`, `invoice`, `price`, `promo`, and `charge`.
None appear. No rule matches anything, so the code falls back to `shipping`, which is wrong.

You can add `billed` to the rule. Next week someone writes "there's an extra $40 on my
statement". Every new phrasing is a new rule, rules start to conflict ("return" also appears in
"I want to return to the old address"), and nobody can say which of 300 keywords still matters.
This is the maintenance problem that machine learning addresses: instead of writing the logic,
you collect labeled examples and let an algorithm derive the logic from them.

### Intuition, built step by step

**Step 1: describe each input as features.** A **feature** is one measurable property of an
input that the model can use. For tickets, the features in this lesson are the words: which
words appear, and how often. A feature is to a model what a column is to a database query: the
model can only use information that is present in its features.

**Step 2: attach the right answer.** A **label** is the correct output for an example, here the
team the ticket belongs to. A **labeled example** is a pair (features, label). The CSV file has
500 of them.

**Step 3: choose a model with adjustable parts.** A **model** is a function from features to a
prediction whose behavior depends on numbers called **parameters**. For the word-counting model
below, the parameters are word frequencies per category.

**Step 4: fit the parameters to the examples.** **Training** (also called fitting) is the
process that sets the parameters from labeled examples. For this model, training is counting.
For most models (02.02), training is a search that adjusts parameters to reduce error.

**Step 5: use the model on new inputs.** **Inference** (also called prediction) is running the
trained model on an input it hasn't seen, to produce an output. Training happens once, offline,
and can be expensive. Inference happens on every request and must be fast.

**Step 6: grade on unseen data.** The goal is not to score well on the training examples; a
lookup table could do that. The goal is **generalization**: performing well on new examples
from the same kind of source. You measure it by holding out a **test set**, examples the model
never sees during training, and scoring on those.

### The kinds of learning

The setup above, learning from inputs paired with correct answers, is one of three broad kinds.

| Kind | What the data looks like | What the model learns | Examples |
|---|---|---|---|
| **Supervised learning** | inputs with labels | a mapping from input to label | ticket routing (this lesson), spam filtering, price prediction (02.02) |
| **Unsupervised learning** | inputs only, no labels | structure in the data: groups, similarity, compressed representations | clustering customers, topic discovery, embeddings (03.02) |
| **Reinforcement learning** | an environment that gives rewards for actions | a policy: which action to take in each situation | game-playing agents, robot control, tuning chat models from human preference scores |

Supervised tasks split further by output type. **Classification** predicts one of a fixed set of
categories (six teams here). **Regression** predicts a number (a shipping cost in 02.02).

Large language models combine these. Their main training phase is often called
**self-supervised**: the labels come from the data itself, because the "correct answer" for
each position in a text is simply the next word. No person labels anything, yet the training
mechanics are those of supervised learning. Later phases add supervised examples of good
answers and reinforcement learning from preference scores (Module 03).

### The nested definitions

```mermaid
flowchart TB
    subgraph AI["Artificial intelligence: machines doing tasks that seem to need intelligence"]
        R["Rules / search / expert systems<br/>(logic written by people)"]
        subgraph ML["Machine learning: logic learned from data"]
            C["Classic ML<br/>linear models, trees, Naive Bayes"]
            subgraph DL["Deep learning: many-layer neural networks"]
                subgraph GA["Generative AI: models that produce new content"]
                    LLM["Large language models"]
                end
            end
        end
    end
```

*What to notice:* each ring is a subset of the one outside it. An LLM is a deep learning model,
which is a machine learning model, which is a kind of AI.

- **AI** is the umbrella goal. Hand-written rules count.
- **Machine learning** learns parameters from data by minimizing an error (02.02). It needs labeled examples for tasks like classification.
- **Deep learning** uses neural networks with many layers (02.04). The layers learn useful features themselves, so you don't hand-engineer them.
- **Generative AI** models learn the distribution of their training data (text, images, code) and sample new examples from it. LLMs are trained to predict the next token on huge amounts of mostly unlabeled text (Module 03).

A **distribution** here means "how likely each possible output is". A model that has learned the
distribution of support emails can say that "My order hasn't" is likely to continue with
"arrived" and unlikely to continue with "photosynthesis", and it can **sample**: pick a likely
continuation, then the next, and so build new text. A classifier like the one in this lesson is
a **discriminative** model: it only learns to tell categories apart. A **generative** model
learns enough about the data to produce new examples of it.

```mermaid
flowchart LR
    subgraph T["Training (once, offline)"]
        D[labeled examples] --> FIT[fit: count words per category]
        FIT --> M[(model parameters)]
    end
    subgraph I["Inference (per request)"]
        Q[new ticket text] --> P[predict: score every category]
        M --> P
        P --> O[category]
    end
```

*What to notice:* the only thing passed from training to inference is the parameters; the
training examples themselves are not needed to make a prediction.

### Precise definition: the learned model in this lesson

`WordWeightModel` is **Naive Bayes**, one of the oldest text classifiers. Training counts how
often each word appears in each category. To classify, it adds up log-probabilities:

score(category) = log P(category) + Σ log P(word | category)

- P(category) is the share of training tickets in that category.
- P(word | category) is (count of word in category + 1) / (total words in category + vocabulary size). The "+1" (Laplace smoothing) keeps a single unseen word from making a category impossible.
- Logs turn a product of many small probabilities into a sum that doesn't underflow to zero.

It is "naive" because it assumes words are independent given the category. They aren't, but
the method works surprisingly well.

Every symbol, in words:

- P(category) is the **prior**: how common the category is before you read the text. If 2 of 3
  training tickets are billing, the prior for billing is 2/3.
- P(word | category), read "probability of word given category", is the **likelihood** of
  seeing that word in a ticket of that category. It is estimated from counts.
- Σ means "add up over every word in the message, including repeats".
- **Vocabulary size** V is the number of distinct words seen anywhere in training. `main.py`
  learned 268.
- log is the natural logarithm (`math.log`). It turns multiplication into addition: log(a × b) =
  log a + log b. Every probability is between 0 and 1, so every log is zero or negative, and a
  higher (less negative) score means more evidence.
- The prediction is the category with the highest score: `max(..., key=log_score)`.

**Laplace smoothing** (also called add-one smoothing) adds 1 to every word count and adds V to
the denominator so the probabilities over the vocabulary still add up to 1. Without it, a word
that never appeared in a category gets probability 0, and one zero wipes out all other
evidence, because anything times 0 is 0.

**Why the formula has this shape.** The model is an application of Bayes' rule: the probability
of a category given the words is proportional to the prior times the probability of the words
given the category. Computing "the probability of this exact sequence of words given billing"
is impossible with little data, so the naive assumption replaces it with a product of one
probability per word. Taking logs turns that product into the sum above.

### Worked example by hand

Three training texts, after lowercasing and splitting into words with the `[a-z]+` pattern:

| # | Text | Label |
|---|---|---|
| 1 | refund my order | returns |
| 2 | charged twice | billing |
| 3 | charged wrong price | billing |

**Training: count.**

- Category counts: returns 1, billing 2, total 3. Priors: P(returns) = 1/3, P(billing) = 2/3.
- Word counts in returns: refund 1, my 1, order 1. Total words in returns: 3.
- Word counts in billing: charged 2, twice 1, wrong 1, price 1. Total words in billing: 5.
- Vocabulary: refund, my, order, charged, twice, wrong, price. V = 7.

**Smoothed likelihoods** for the two words we will need:

| Word | returns: (count + 1) / (3 + 7) | billing: (count + 1) / (5 + 7) |
|---|---|---|
| refund | (1 + 1) / 10 = 0.2 | (0 + 1) / 12 ≈ 0.0833 |
| charged | (0 + 1) / 10 = 0.1 | (2 + 1) / 12 = 0.25 |

**Inference: score the message "refund charged".**

| Term | returns | billing |
|---|---|---|
| log prior | log(1/3) = −1.0986 | log(2/3) = −0.4055 |
| log P(refund \| ·) | log(0.2) = −1.6094 | log(1/12) = −2.4849 |
| log P(charged \| ·) | log(0.1) = −2.3026 | log(3/12) = −1.3863 |
| **score** | **−5.0106** | **−4.2767** |

Billing has the higher (less negative) score, so the model predicts billing. Read the table
column by column to see why: "refund" pulled towards returns, but "charged" pulled harder
towards billing (it appeared twice there), and billing started with a larger prior.

To turn scores into probabilities, undo the logs and normalize. e^−5.0106 ≈ 0.006667 and
e^−4.2767 ≈ 0.013889. Billing's share is 0.013889 / (0.006667 + 0.013889) ≈ 0.68, so the model
is about 68% confident. In practice, Naive Bayes confidence numbers are often too extreme,
because the independence assumption counts correlated words as separate evidence.

**What smoothing prevents.** Without the +1, P(charged | returns) = 0/3 = 0 and
P(refund | billing) = 0/5 = 0. Both categories then contain a zero, both products are 0, and
`math.log(0)` raises `ValueError: math domain error`. One unfamiliar word would make every
category impossible. Experiment 2 asks you to see this in the real model.

**Why logs.** A real ticket has 20 to 50 words, and each likelihood is small. 0.01 multiplied by
itself 200 times is 10⁻⁴⁰⁰, far below the smallest positive number a Python float can hold
(about 5 × 10⁻³²⁴), so the product becomes exactly 0.0 for every category. The sum of logs,
200 × log(0.01) ≈ −921, is an ordinary number.

### Rules versus learning, side by side

| Question | Rules (`rule_classify`) | Learned (`WordWeightModel`) |
|---|---|---|
| Who writes the logic? | a person, as keyword lists | counting over labeled examples |
| How do you improve it? | edit the lists | add labeled examples and retrain |
| What happens with no matching words? | falls back to `shipping` | still picks the best-scoring category |
| Can you explain a decision? | yes, the matched keywords | yes, per-word contributions as in the table above |
| Cost to build | knowledge of the domain | labeled data |

### An honest note about the data

The course's 500 tickets are generated from templates, so on them both approaches score 100%
(steps 2 and 3). Step 4 tests twelve messages written in new words, the way real customers
write. Rules get 25%, because most messages fall through to the default. The learned model gets
50%: it only knows the 268 words it has seen. Neither understands *meaning*. "Billed me two
times" and "charged twice" share no words. Embeddings (03.02) and LLMs (Module 04) fix exactly
this.

In counts, 25% is 3 of the 12 messages and 50% is 6 of 12. This is the core lesson about
generalization: the held-out templated tickets came from the *same* source as the training
tickets, so they were a weak test. The twelve hand-written messages came from a different
distribution, which is what production traffic often looks like. A gap between "test set" and
"real world" performance is called **distribution shift**, and it is one of the most common ways
ML systems fail after launch.

### Why it is designed this way

- **Why learn at all instead of writing more rules?** Rules scale with human effort per case.
  Learned models scale with data, which is often cheaper to collect (support teams label
  tickets every day just by routing them).
- **Why Naive Bayes here?** It trains by counting, has no settings to tune, needs no libraries,
  and is fully inspectable, so you can verify every number by hand. More accurate classic
  models (logistic regression, 02.03) learn word weights by gradient descent (02.02) instead of
  counting, and handle correlated words better.
- **Why a deterministic split?** Holding out tickets whose IDs end in 0 or 5 gives the same split
  on every run and machine, so results are reproducible and CI can check them.

### Variants and related ideas

- **Bag of words** is the general name for representing text as word counts and ignoring order.
  "Dog bites man" and "man bites dog" look identical to it.
- **TF-IDF** reweights word counts so that words common to every document (such as "the")
  count less. It is a standard feature for classic text models and keyword search (Module 06).
- **Logistic regression and decision trees** (02.03) are the next classic models you will meet.
- **Embeddings** (03.02) represent text as vectors in which texts with similar meaning are close,
  even when they share no words. That fixes the "billed" versus "charged" problem.
- **Zero-shot classification with an LLM** (04.05): describe the categories in a prompt and let
  the model choose, with no training data at all.

### Failure modes and limits

- **Unknown words carry no signal.** Words outside the vocabulary get the same small smoothed
  probability in each category (it differs slightly with category size), so they can't help.
- **Spurious features.** `top_words()` lists `this`, `about`, and `went` as strong signals.
  They are template artifacts. A model learns whatever separates the labels in the training
  data, including accidents of how that data was produced.
- **Class imbalance.** A category with few examples gets a small prior and noisy counts, so the
  model rarely predicts it. Accuracy can look high while one category is almost never right;
  Exercise 3's per-class recall exposes this.
- **Overconfidence.** Correlated words ("tracking", "number", "shipped") are counted as
  independent evidence, which pushes probabilities towards 0 or 1.
- **Label noise.** If 10% of training tickets were routed to the wrong team, the model learns
  those mistakes as well.

### Check your understanding

1. Classify each as supervised, unsupervised, or reinforcement learning: (a) grouping 10,000
   customers into segments with no predefined segment names; (b) predicting delivery time from
   past deliveries with known times; (c) an agent that learns to play a game from its score.

   <details><summary>Answer</summary>

   (a) Unsupervised: there are no labels. (b) Supervised regression: inputs with known numeric
   answers. (c) Reinforcement learning: the only feedback is a reward signal from the
   environment.

   </details>

2. Using the worked example's training data, score the message "refund twice" for both
   categories. Which wins?

   <details><summary>Answer</summary>

   Returns: log(1/3) + log(2/10) + log(1/10) = −1.0986 − 1.6094 − 2.3026 = −5.0106.
   Billing: log(2/3) + log(1/12) + log(2/12) = −0.4055 − 2.4849 − 1.7918 = −4.6821.
   Billing wins, mostly because of its larger prior and "twice" appearing in billing.

   </details>

3. Why is scoring 100% on the held-out templated tickets weak evidence that the model will work
   in production?

   <details><summary>Answer</summary>

   The held-out tickets came from the same templates as the training tickets, so they reuse the
   same words. Production messages come from a different distribution (new phrasings), and
   step 4 shows accuracy dropping to 50% on such messages.

   </details>

4. What is the difference between training and inference for `WordWeightModel`, and what is
   passed from one to the other?

   <details><summary>Answer</summary>

   Training (`fit`) counts words per category and categories overall, once. Inference
   (`predict`) uses those counts to score a new text, per request. Only the counts and
   vocabulary (the parameters) are passed; the training texts are not needed at inference time.

   </details>

5. Is an LLM a supervised or an unsupervised learner?

   <details><summary>Answer</summary>

   Its main training phase is self-supervised: the target for each position is the next word of
   the text itself, so no human labels are needed, but the mechanics are those of supervised
   learning. Later phases add supervised examples and reinforcement learning from preference
   scores.

   </details>

## Code Walkthrough

- `load_split()` holds out tickets whose IDs end in 0 or 5: a deterministic 80/20 split, so results are reproducible.
- `rule_classify()` counts keyword hits per category and falls back to `shipping`, the most common category, which is a sensible default.
- `WordWeightModel.fit()` is only counting with `Counter`. `predict()` takes the `max` over categories of `log_score`.
- `top_words()` shows what the model "learned to trust". Some choices (`this`, `about`, `went`) are artifacts of the templates, not real signal, which is a preview of overfitting (02.06).

## Run It

```bash
uv run python modules/02-ai-foundations/01-ai-ml-dl-genai/main.py
```

Output (captured in CI; trimmed):

```text
[Step 2] Classic AI: hand-written rules
------------------------------------------------------------------------
  rule accuracy on test set    100.0%

[Step 3] Machine learning: learn word weights from labeled examples
------------------------------------------------------------------------
  vocabulary learned           268 words
  ML accuracy on test set      100.0%
  category        words the model learned to trust
  --------------  --------------------------------------------
  account         account, points, email, rewards, about
  billing         price, charged, code, dropped, went
  product_defect  this, warranty, claim, first, safety
  returns         return, exchange, window, received, returned
  shipping        tracking, says, before, address, where
  sizing          torso, wide, feet, does, length

[Step 4] New phrasing: does either approach generalize?
------------------------------------------------------------------------
  message                                       truth           rules         learned
  --------------------------------------------  --------------  ------------  --------------
  The box never showed up and it has been two   shipping        shipping      account (x)
  You billed me two times for one jacket        billing         shipping (x)  billing
  The stove valve is spewing gas                product_defect  shipping (x)  product_defect
  Can I swap these boots for a larger pair?     returns         shipping (x)  sizing (x)
  ...
  rules accuracy               25%
  learned accuracy             50%
  Both only know words they have seen. Embeddings (03.02) and LLMs (Module 04) help.
```

## Experiment

1. Add three of the `NEW_PHRASING` messages (with labels) to the training data and rerun. How much does the learned accuracy improve? Could you do the same with rules?
2. Remove the `+ 1` smoothing in `log_score`. What happens to a message containing one unknown word?
3. Write rules that get 100% on `NEW_PHRASING`, then write three new test messages a colleague might send. Do your rules survive?
4. Change `top_words` to require `all_counts[w] >= 20`. Do the lists look more sensible?

## Exercises

Open `exercises.py`.

1. **Easy:** `which_approach(description)`: classify system descriptions into the four layers.
2. **Medium:** `learn_keywords(examples)`: derive keyword rules automatically from labeled data.
3. **Hard:** `evaluate(predict, examples)`: accuracy and per-class recall for any classifier function.

```bash
uv run pytest modules/02-ai-foundations/01-ai-ml-dl-genai --target=exercises
```

## Common Pitfalls

- **Testing on the training data.** Scores look perfect and mean nothing. Always hold out data the model never saw.
- **Trusting benchmark data that's easier than production.** Templated or cleaned data overstates accuracy, as steps 2–4 show.
- **Calling everything "AI".** A rules engine and an LLM have very different costs, failure modes, and maintenance needs. Name the actual technique.
- **Assuming ML needs to be complex.** Naive Bayes trains in milliseconds and is still a strong baseline. Try simple first.
- **Reporting only overall accuracy.** With imbalanced categories, a model can score well overall while failing a small category almost every time. Check per-class recall (Exercise 3).
- **Reading model confidence as truth.** A Naive Bayes "68% billing" is a score from a simplified model, not a calibrated probability.

## Industry Reality Check

- **Established:** rules plus classic ML are still everywhere: fraud, routing, forecasting. They're cheap, fast, and explainable.
- **Emerging:** LLMs used as general classifiers through prompting (zero training data) or as feature extractors. Module 04.05 measures this on the same tickets.
- **Likely hype:** "generative AI replaces all other ML." For a fixed set of labels and plenty of examples, a small trained model is often cheaper, faster, and as accurate as an LLM.

## Key Takeaways

- AI ⊃ machine learning ⊃ deep learning ⊃ generative AI.
- Machine learning replaces hand-written logic with parameters learned from examples.
- Hold out test data; templated or easy data overstates real accuracy.
- Word-counting models don't know that different words can mean the same thing; embeddings and LLMs do.
- Simple baselines (rules, Naive Bayes) are the yardstick for every fancier model.

## Go Deeper

- 🎥 **But what is a neural network?**, 3Blue1Brown (Beginner). The best visual introduction to what "learning" means for a network. [youtube.com](https://www.youtube.com/watch?v=aircAruvnKk)
- 📘 **The Hundred-Page Machine Learning Book**, Andriy Burkov (Beginner). A compact map of the whole field. [themlbook.com](https://themlbook.com/)
- 🛠 **scikit-learn: Naive Bayes**, scikit-learn documentation (Intermediate). The production implementations of the model built by hand here. [scikit-learn.org](https://scikit-learn.org/stable/modules/naive_bayes.html)

## Next

[02.02 — How Machines Learn](../02-how-machines-learn/README.md)
