# 03.03 — From N-grams to Neural Language Models
> Prerequisites: [03.02](../02-embeddings/README.md) | Time: 1 h | Requires: local
> Library versions: torch 2.15.0 (CPU)

## Learning Objectives

You will be able to:

1. Define a language model as a probability distribution over the next token given the previous ones.
2. Build unigram, bigram, and trigram models from counts, with add-k smoothing.
3. Generate text by sampling from a language model.
4. Measure language models with perplexity on held-out text, and explain the bias-variance trade-off between short and long contexts.
5. Train a neural next-word model and say what it gains (and where it overfits) compared with counting.

## Connecting to What You Know

A language model is autocomplete with probabilities. Given the text so far, it returns a
ranked list of next tokens with a probability for each. An n-gram model is a lookup table
keyed by the previous n−1 words, like a cache keyed on recent history. The longer the key,
the more precise the prediction, and the more often the key has never been seen.

## The Big Idea (Plain English)

If someone says "Pitch your…", you guess "tent" because you've heard that phrase before. A
bigram model only remembers the last word. A trigram remembers two. Remember too little and
guesses are vague; remember too much and you've rarely heard that exact phrase, so you have
nothing to go on. Neural models fix this by learning that similar words lead to similar next
words, so experience with one phrase transfers to others.

## Where You've Seen This

Phone keyboard suggestions, search autocomplete, and older speech-recognition systems used
n-gram models for decades. Every LLM since GPT is the neural version of the same objective:
predict the next token. Perplexity (or its log, cross-entropy loss) is the number printed in
every LLM training log.

## How It Actually Works

### The n-gram model

P(wₜ | wₜ₋₁) = (count(wₜ₋₁, wₜ) + k) / (count(wₜ₋₁) + k·|V|)

Count how often each word follows each context. **Add-k smoothing** adds a small pseudo-count k
to every possible next word, so unseen pairs get a small probability instead of zero. One zero
would make a whole held-out sentence "impossible", with infinite perplexity.

### Perplexity

Perplexity = exp( −(1/N) Σ log P(wₜ | context) )

It is the model's average "branching factor": perplexity 30 means the model is as uncertain as
if it were choosing uniformly among 30 words at each step. Lower is better, and it must be
measured on **held-out** text. A model that memorized its training text scores well there and
poorly elsewhere.

| model | train perplexity | held-out perplexity |
|---|---|---|
| 1-gram | 155.7 | 362.2 |
| 2-gram | 32.5 | **271.9** |
| 3-gram | 30.7 | 334.2 |
| neural bigram | 6.4 | 369.6 |

The bigram generalizes best on this tiny corpus (780 training words). The trigram has seen too
few two-word contexts. The neural model memorizes the training text almost perfectly (6.4) but
generalizes no better, a vivid case of overfitting (02.06): with 21,515 parameters and 780
examples, memorizing is easier than learning. With millions of documents, the neural approach
wins decisively, which is why LLMs exist.

### The neural version

```mermaid
flowchart LR
    W["previous word id"] --> E["Embedding: learned 32-d vector"]
    E --> L["Linear: 32 -> 330 scores"]
    L --> S["softmax: P(next word)"]
    S --> CE["cross-entropy with the true next word"]
```

*What to notice:* the counting table is replaced by learned vectors. Words used in similar
places get similar vectors (03.02), so what the model learns about "tent" partly transfers to
"pack". An LLM keeps this shape and replaces "previous word" with "the previous thousands of
tokens", read through Transformer layers (03.05).

Cross-entropy loss is the mean negative log-probability of the true next token, so
perplexity = e^loss. The same number connects n-grams, this model, and LLM training curves.

## Code Walkthrough

- `tokenize()` lowercases and keeps words plus `.` and `,`.
- `NGramModel.fit` pads the start with `<s>` and fills `counts[context][next] += 1`. `prob()` applies add-k smoothing over the vocabulary, including `<unk>` for unseen words.
- `generate()` samples the next word in proportion to its count (`rng.choices`). It stops if a context was never seen, which is why longer n-grams stall on short corpora.
- `train_neural()` trains `NeuralBigram` (an `nn.Embedding` plus `nn.Linear`) with full-batch Adam, and reports `exp(cross-entropy)` as perplexity.

## Run It

```bash
uv run python modules/03-language-models/03-ngrams-to-neural-lm/main.py
```

Output (captured in CI; sampled lines vary with the seed):

```text
[Step 1] The task: predict the next word
------------------------------------------------------------------------
  tokens (train / held-out)    780 / 87
  vocabulary                   330
  after 'the'  count  P(next | the)
  -----------  -----  -------------
  trail        4      0.091
  store        2      0.045
  tent         2      0.045
  ...
[Step 2] Generate text by sampling the next word, again and again
------------------------------------------------------------------------
  1-gram                       a tent a . night the rain you to before and , the the , streams
  2-gram                       a tent . a long trip . seams , so the more carefully you can adjust
  3-gram                       a tent . a filter removes bacteria and protozoa . boiling kills almost everything . chemical

[Step 3] Perplexity on held-out text (lower is better)
------------------------------------------------------------------------
  model   train perplexity  held-out perplexity
  ------  ----------------  -------------------
  1-gram  155.7             362.2
  2-gram  32.5              271.9
  3-gram  30.7              334.2
  Trigrams memorize the training text but have seen too few contexts to generalize.

[Step 4] A neural bigram model: learned word vectors instead of a count table
------------------------------------------------------------------------
  parameters                   21515
  train / held-out perplexity  6.4 / 369.6
  neural P(next | the), top 5  [('trail', 0.088), ('tent', 0.046), ('store', 0.042), ('stove', 0.042), ('top', 0.042)]
```

The 1-gram output is word salad, the 2-gram output is fluent for a few words at a time, and the
3-gram output copies a whole passage from the guide's section on water.

## Experiment

1. Change `k` (smoothing) from 0.1 to 0.01 and 1.0. Which n-gram order wins at each setting?
2. Concatenate the ticket subjects and bodies from `data/support_tickets.csv` onto the corpus. Does the trigram beat the bigram with more data?
3. Add `weight_decay=1e-1` to the neural model's optimizer. Does the held-out perplexity improve?
4. Generate from the 2-gram model 5 times with different seeds. Is any sentence copied verbatim from the guide?

## Exercises

Open `exercises.py`.

1. **Easy:** `bigram_counts(tokens)`.
2. **Medium:** `next_word_probs(counts, prev, vocab, k)`: smoothed probabilities that sum to 1.
3. **Hard:** `perplexity(probabilities)`, with input validation. Then use it to score your bigram model on the last 10% of the guide.

```bash
uv run pytest modules/03-language-models/03-ngrams-to-neural-lm --target=exercises
```

## Common Pitfalls

- **Reporting training perplexity.** It rewards memorization. Always report held-out numbers.
- **Zero probabilities.** Without smoothing one unseen pair makes perplexity infinite.
- **Comparing perplexities across tokenizers.** Perplexity per word and per subword token aren't comparable.
- **Assuming lower perplexity means a more helpful assistant.** It measures prediction, not truthfulness or instruction-following (03.08).

## Industry Reality Check

- **Established:** next-token prediction as the pretraining objective for LLMs, and cross-entropy (perplexity) as the training metric.
- **Emerging:** objectives that predict several tokens at once, and models that generate multiple tokens per step for speed.
- **Likely hype:** "it just predicts the next word, so it can't reason." The objective is simple, but predicting text written by people who reason requires modeling a lot of that reasoning. How far that goes is an open, measurable question, not settled by the objective's simplicity.

## Key Takeaways

- A language model assigns P(next token | previous tokens); generation samples from it repeatedly.
- N-gram models count; smoothing keeps unseen combinations possible.
- Perplexity = e^(cross-entropy) on held-out text. Lower is better.
- Longer contexts help only with enough data. Here the bigram beat the trigram.
- Neural models replace count tables with learned vectors. On 780 words they overfit; at web scale they win.

## Go Deeper

- 📘 **Speech and Language Processing, chapter 3: N-gram Language Models**, Jurafsky and Martin (Intermediate). The standard textbook treatment, free online. [web.stanford.edu](https://web.stanford.edu/~jurafsky/slp3/)
- 🎥 **The spelled-out intro to language modeling: building makemore**, Andrej Karpathy (Intermediate). Bigram counting to a neural bigram, the same arc as this lesson. [youtube.com](https://www.youtube.com/watch?v=PaCmpygFfXo)
- 📄 **A Neural Probabilistic Language Model**, Bengio et al., 2003 (Advanced). The paper that introduced learned word vectors for language modeling. [jmlr.org](https://www.jmlr.org/papers/v3/bengio03a.html)

## Next

[03.04 — Attention from Scratch](../04-attention-from-scratch/README.md)
