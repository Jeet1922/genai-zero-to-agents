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

## The Big Idea (Plain English)

To teach someone to sort mail, you can hand them a rulebook ("anything with 'invoice' goes to
Finance") or show them a thousand already-sorted letters and let them work out the patterns. The
rulebook breaks when a letter uses new words. The learner breaks too, but less often, and
improves when you show them more letters. Generative AI is a learner that read most of the
library and can **write** new letters, not just sort them.

## Where You've Seen This

| Layer | Everyday product |
|---|---|
| Rules (classic AI) | email filters you set up yourself, tax software, fraud rules such as "flag orders over $5,000" |
| Machine learning | credit scoring, spam filters that learn, product recommendations, demand forecasting |
| Deep learning | photo tagging, speech-to-text, translation |
| Generative AI | chat assistants, code completion, image generators, support-reply drafting |

## How It Actually Works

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

### The learned model in this lesson

`WordWeightModel` is **Naive Bayes**, one of the oldest text classifiers. Training counts how
often each word appears in each category. To classify, it adds up log-probabilities:

score(category) = log P(category) + Σ log P(word | category)

- P(category) is the share of training tickets in that category.
- P(word | category) is (count of word in category + 1) / (total words in category + vocabulary size). The "+1" (Laplace smoothing) keeps a single unseen word from making a category impossible.
- Logs turn a product of many small probabilities into a sum that doesn't underflow to zero.

It is "naive" because it assumes words are independent given the category. They aren't, but
the method works surprisingly well.

### An honest note about the data

The course's 500 tickets are generated from templates, so on them both approaches score 100%
(steps 2 and 3). Step 4 tests twelve messages written in new words, the way real customers
write. Rules get 25%, because most messages fall through to the default. The learned model gets
50%: it only knows the 268 words it has seen. Neither understands *meaning*. "Billed me two
times" and "charged twice" share no words. Embeddings (03.02) and LLMs (Module 04) fix exactly
this.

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
