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

If someone says "Pitch your…", you guess "tent" because you've heard that phrase before.
Imagine making that guessing explicit with a notebook. Every time you hear a word, you open the
notebook to that word's page and make a tally mark next to the word that came right after it.
After a year, the page for "pitch" has 40 marks next to "your", 15 next to "the", and 2 next
to "black". To guess what follows "pitch", you open its page and pick in proportion to the
marks. That notebook is a **bigram model**: one page per previous word.

Now improve it: give each *pair* of words its own page, so "pitch your" and "pitch black" have
separate pages. Guesses get sharper, because "pitch your" almost always continues with "tent".
That is a **trigram model**. But the number of pages explodes, and most of them have only one
or two marks, or none. The first time someone says "pitch your hammock", the page for "your
hammock" is blank and the notebook has nothing to offer. Remember too little and guesses are
vague; remember too much and you've rarely heard that exact phrase.

A person handles this by knowing that a hammock is like a tent, so what usually follows "tent"
is a fair guess after "hammock" too. Neural models do the same thing: they learn a vector for
each word (03.02), and words used in similar places get similar vectors and therefore similar
predictions. Experience with one phrase transfers to others.

Where the analogy breaks down: the notebook is literally how n-gram models work, but a neural
model keeps no tallies at all. It stores a fixed set of learned numbers and computes its
prediction from them. And a person guessing the next word uses the meaning of the whole
conversation, while a bigram model sees exactly one previous word and nothing else.

## Where You've Seen This

Phone keyboard suggestions, search autocomplete, and older speech-recognition systems used
n-gram models for decades. Every LLM since GPT is the neural version of the same objective:
predict the next token. Perplexity (or its log, cross-entropy loss) is the number printed in
every LLM training log.

## How It Actually Works

### The problem: give every possible text a probability

A **language model** is a function that assigns a probability to a piece of text, or
equivalently, given some text, a probability to each possible next token. That one ability
covers a lot: autocomplete ranks next words by probability, a speech recognizer picks the
transcript that the language model finds most likely, and a chatbot generates a reply by
picking a next token, appending it, and asking again.

The naive way to build one is a lookup table with one probability per possible sentence. It
fails immediately. Our field guide has a vocabulary of 330 words. The number of different
10-word sequences is 330¹⁰, about 1.5 × 10²⁵. No corpus contains more than a vanishing
fraction of them, so almost every sentence you would want to score has never been seen, and a
table would give it probability zero. We need a way to build a sentence's probability from
pieces that *have* been seen often enough to count.

### Intuition, built step by step

**Step 1: one word at a time.** Instead of scoring "pitch your tent early" in one go, ask four
smaller questions: how likely is "pitch" to start a sentence; given "pitch", how likely is
"your"; given "pitch your", how likely is "tent"; given "pitch your tent", how likely is
"early". Multiplying those four answers gives exactly the probability of the whole sentence.
This is a rule of probability, not an approximation (the chain rule, defined below).

**Step 2: forget most of the history.** The later questions still condition on long histories
that are rarely seen. The **Markov assumption** cuts the history short: pretend the next word
depends only on the last n − 1 words. With n = 2 (a bigram model) we only ever ask "given the
previous word, how likely is this word?". There are at most 330 × 330 = 108,900 such
questions, and many of them are answered by the training text.

**Step 3: answer each question by counting.** P(your | pitch) ≈ (times "pitch your" occurs) ÷
(times "pitch" occurs). This is the notebook from the Big Idea. It is the **maximum likelihood
estimate**: the probabilities that make the training text as likely as possible.

**Step 4: never say never.** A pair that never occurred gets count 0 and probability 0, and one
zero makes the whole product zero. **Smoothing** moves a little probability onto unseen pairs.

**Step 5: score the model.** Run it over text it did not train on and measure how surprised
it was on average. That number is perplexity.

### Precise definition

Notation:

- w₁, w₂, …, w_N: the tokens of a text, in order. N is the number of tokens.
- P(A | B): the probability of A given that B happened. Read "|" as "given".
- V: the vocabulary, the set of tokens the model knows. |V| is its size. In `main.py` it includes `<unk>`, the stand-in for any word not seen in training.
- count(x, y): how many times token x is immediately followed by token y in the training text. count(x) is how many times x appears as a context (sum over all y).
- k: the smoothing pseudo-count, a small positive number (0.1 in `main.py`).

**Chain rule of probability.** For any sequence,

P(w₁, w₂, …, w_N) = P(w₁) × P(w₂ | w₁) × P(w₃ | w₁, w₂) × … × P(w_N | w₁, …, w_N₋₁)

Each factor is "the probability of the next token given everything before it". This is exact.

**n-gram approximation.** Replace each full history by the last n − 1 tokens. For a bigram
model (n = 2), P(wₜ | w₁, …, wₜ₋₁) ≈ P(wₜ | wₜ₋₁). The code pads the start with `<s>`, a
start-of-text marker, so the first word is predicted from `<s>`.

**Add-k smoothed estimate:**

P(wₜ | wₜ₋₁) = (count(wₜ₋₁, wₜ) + k) / (count(wₜ₋₁) + k·|V|)

The numerator adds k to every pair's count, seen or not. The denominator adds k once for each
of the |V| possible next words, so the probabilities over all next words still sum to 1. With
k = 0 this is the plain counting estimate.

**Perplexity** on a text of N tokens:

Perplexity = exp( −(1/N) Σₜ log P(wₜ | context) )

Here log is the natural logarithm (base e) and exp is its inverse. Read it inside out. Each
P(wₜ | context) is the probability the model gave to the token that actually came next.
−log P turns it into a "surprise" score: 0 when the model was certain and right, large when it
gave the true token little probability. (1/N) Σ averages the surprise over all tokens. exp
converts the average back to a count of choices. Perplexity is the model's average
**branching factor**: perplexity 30 means the model is as uncertain as if it were choosing
uniformly among 30 words at each step. A model that spreads probability evenly over V words
has perplexity exactly V. Lower is better, and it must be measured on **held-out** text, text
the model never trained on.

**Cross-entropy** is the average surprise itself, −(1/N) Σₜ log P(wₜ | context), also called
the average **negative log-likelihood**. So perplexity = e^(cross-entropy). When a neural
network outputs a probability for every vocabulary word and the correct answer is one word,
PyTorch's `CrossEntropyLoss` reduces to exactly −log P(true next word), averaged over the
batch. Training a neural language model to minimize cross-entropy is the same as training it to
minimize perplexity.

### Worked example by hand

Training corpus, two sentences, tokenized the way `tokenize()` does it:

`the tent is dry . the stove is hot .`

That is 10 tokens. The vocabulary is `.`, `dry`, `hot`, `is`, `stove`, `tent`, `the`, plus
`<unk>`, so |V| = 8. Padding with one `<s>` and counting every (previous, next) pair gives the
bigram table (the notebook):

| previous word | next words seen (count) | count(previous) |
|---|---|---|
| `<s>` | the (1) | 1 |
| the | tent (1), stove (1) | 2 |
| tent | is (1) | 1 |
| is | dry (1), hot (1) | 2 |
| dry | . (1) | 1 |
| . | the (1) | 1 |
| stove | is (1) | 1 |
| hot | . (1) | 1 |

**Score "the stove is dry" without smoothing (k = 0).**

| t | prediction | count / count(previous) | P |
|---|---|---|---|
| 1 | P(the \| `<s>`) | 1 / 1 | 1.0 |
| 2 | P(stove \| the) | 1 / 2 | 0.5 |
| 3 | P(is \| stove) | 1 / 1 | 1.0 |
| 4 | P(dry \| is) | 1 / 2 | 0.5 |

By the chain rule, P(sentence) = 1.0 × 0.5 × 1.0 × 0.5 = 0.25. The surprises are −log(1.0) = 0
and −log(0.5) = 0.6931, so the cross-entropy is (0 + 0.6931 + 0 + 0.6931) / 4 = 0.3466 and the
perplexity is e^0.3466 = 1.414. Equivalently, perplexity = 0.25^(−1/4) = √2. The model hesitated
between two words twice and was sure twice.

**Now with add-k smoothing, k = 0.1** (the `main.py` default). Every denominator gains
k·|V| = 0.1 × 8 = 0.8.

| t | prediction | (count + 0.1) / (count(previous) + 0.8) | P | −log P |
|---|---|---|---|---|
| 1 | P(the \| `<s>`) | 1.1 / 1.8 | 0.6111 | 0.4925 |
| 2 | P(stove \| the) | 1.1 / 2.8 | 0.3929 | 0.9343 |
| 3 | P(is \| stove) | 1.1 / 1.8 | 0.6111 | 0.4925 |
| 4 | P(dry \| is) | 1.1 / 2.8 | 0.3929 | 0.9343 |

Cross-entropy = (0.4925 + 0.9343 + 0.4925 + 0.9343) / 4 = 0.7134. Perplexity = e^0.7134 =
2.041. Smoothing made the model less confident on text it has seen, because some probability
now goes to the unseen pairs.

**Why that matters: score "the hot stove is".** It is ordinary English, but the pairs "the hot"
and "hot stove" never occurred in training.

| t | prediction | (count + 0.1) / (count(previous) + 0.8) | P | −log P |
|---|---|---|---|---|
| 1 | P(the \| `<s>`) | 1.1 / 1.8 | 0.6111 | 0.4925 |
| 2 | P(hot \| the) | 0.1 / 2.8 | 0.0357 | 3.3322 |
| 3 | P(stove \| hot) | 0.1 / 1.8 | 0.0556 | 2.8904 |
| 4 | P(is \| stove) | 1.1 / 1.8 | 0.6111 | 0.4925 |

Cross-entropy = 7.2076 / 4 = 1.8019, perplexity = e^1.8019 = 6.061. Without smoothing, step 2
would be 0 / 2 = 0, log(0) is minus infinity, and the perplexity would be infinite: one unseen
pair would make a sensible sentence "impossible". For comparison, a unigram model (n = 1, no
context at all) trained on the same 10 tokens gives "the stove is dry" a perplexity of 7.106,
far worse than the bigram's 2.041, because it ignores which word came before.

### Sparsity: why longer contexts stop helping

The bigram table for the field guide has up to 330 × 330 = 108,900 cells, but only 780
training tokens fill it, so at most 780 cells (0.7%) can be non-zero. A trigram model has
330 × 330 = 108,900 possible two-word *contexts*, most of them never seen even once. This is
**sparsity**: as n grows, each context is seen fewer times, and the counts become too thin to
trust. It is the bias-variance trade-off from 02.06. A short context is biased (it ignores
useful history) but stable. A long context is precise but has high variance (it depends on a
handful of counts).

### Results on the field guide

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

#### How the neural bigram computes a prediction

`NeuralBigram` has two learned parts:

1. An **embedding table** of shape (|V|, 32): one row of 32 numbers per word. Looking up the previous word's row gives its vector e.
2. A **linear layer** with a weight matrix W of shape (|V|, 32) and a bias b of |V| numbers. It computes one score per vocabulary word, the **logits**: logit for word j = (row j of W) · e + bⱼ.

Softmax (02.04) turns the logits into probabilities: P(j) = e^(logitⱼ) / Σᵢ e^(logitᵢ). With
|V| = 331 (330 words plus `<unk>`), the parameter count is 331 × 32 = 10,592 for the
embedding table plus 32 × 331 + 331 = 10,923 for the linear layer, 21,515 in total, the number
step 4 prints. The bigram count table it replaces has 331 × 331 = 109,561 cells.

**Why shared vectors generalize, with numbers.** Take a tiny version: 2-d embeddings and three
possible next words. Suppose training has placed e_tent = [1.0, 0.2] and, because "pack"
appears in similar places, e_pack = [0.9, 0.3]. Let the output rows be W_is = [2.0, 0.0],
W_dry = [0.0, 1.0], W_. = [0.5, 0.5], with zero bias.

| previous word | logit "is" | logit "dry" | logit "." | P("is") | P("dry") | P(".") |
|---|---|---|---|---|---|---|
| tent | 2.0 | 0.2 | 0.6 | 0.708 | 0.117 | 0.175 |
| pack | 1.8 | 0.3 | 0.6 | 0.656 | 0.146 | 0.198 |

For "tent": e^2.0 = 7.389, e^0.2 = 1.221, e^0.6 = 1.822, which sum to 10.433, so
P("is") = 7.389 / 10.433 = 0.708. Because the two input vectors are close, the two predictions
are close. Every gradient step that teaches the model "tent is" also moves W_is, which raises
P("is" | pack) too, even if "pack is" never appeared. A count table has no such link: its
"tent" row and "pack" row are independent cells.

That sharing only pays off when there is enough data to learn good vectors. On 780 words the
model instead used its 21,515 free numbers to memorize the training pairs (train perplexity
6.4, held-out 369.6).

#### Generating text

Generation repeats one step: compute P(next | context), **sample** one token in proportion to
its probability, append it, and move the context forward. Step 2 shows the result for each n.
The 1-gram output ignores context, so it is word salad. The 3-gram output stays fluent because
most of its two-word contexts were seen only once in training, so it has exactly one choice and
copies the guide. Sampling choices such as temperature are covered in 03.07.

### Why it is designed this way

- **Why predict the next token instead of scoring whole texts?** The chain rule makes the two equivalent, and next-token prediction turns any text into millions of training examples with no labeling: every position is a question whose answer is the following token.
- **Why log probabilities?** Multiplying hundreds of probabilities below 1 underflows to 0.0 in floating point. Adding logs is stable, and the average log is comparable across texts of different lengths.
- **Why perplexity instead of accuracy?** Accuracy only checks whether the top guess was right. Perplexity rewards putting high probability on the true token even when it is not the top guess, which is what a sampler needs.
- **Why neural models replaced counting:** counts cannot share information between similar words or contexts, and the table grows as |V|ⁿ. A neural model's size is fixed by its design, it generalizes across similar words, and it can read long contexts (03.04, 03.05).

### Variants and related ideas

- **Backoff and interpolation:** when a trigram context is unseen, fall back to the bigram, or mix the 1-, 2-, and 3-gram estimates with weights. **Kneser-Ney smoothing** is the best-known refined version and was the standard before neural models.
- **Recurrent neural networks** read the text one token at a time and carry a running state vector, so the context is not cut to n − 1 words. Transformers (03.05) replaced them because attention processes all positions in parallel.
- **Token-level models:** LLMs predict subword tokens (03.01), not words. Perplexity per token and per word are different numbers for the same text.

### Failure modes and limits

- **Zero probabilities** without smoothing: one unseen pair gives infinite perplexity.
- **Sparsity:** longer n-grams memorize and then stall (step 2's 3-gram copies the guide; its held-out perplexity of 334.2 is worse than the bigram's 271.9).
- **Overfitting:** a flexible model on little data memorizes, as the neural bigram does here.
- **Fixed, short context:** a bigram cannot connect "valve" to "leaking" three words later. Long-range dependencies need attention (03.04).
- **Probability is not truth.** A model that assigns high probability to fluent text can still be wrong about facts.

### Check your understanding

1. Using the add-k bigram table above (k = 0.1, |V| = 8), what is P(tent | the)? Do all eight values of P(· | the) sum to 1?

<details><summary>Answer</summary>

P(tent | the) = (1 + 0.1) / (2 + 0.8) = 1.1 / 2.8 = 0.3929. P(stove | the) is the same. The other six words each get 0.1 / 2.8 = 0.0357. The total is 2 × 0.3929 + 6 × 0.0357 = 1.0, because the denominator added k once for each of the 8 words.

</details>

2. A model gives the true next token probability 0.25 at every position. What are its cross-entropy and perplexity?

<details><summary>Answer</summary>

Cross-entropy = −log(0.25) = 1.386 (natural log). Perplexity = e^1.386 = 4. It is as uncertain as a uniform choice among 4 tokens.

</details>

3. Why did the trigram beat the bigram on training text (30.7 vs 32.5) but lose on held-out text (334.2 vs 271.9)?

<details><summary>Answer</summary>

On training text every trigram context has been seen, often exactly once, so the trigram predicts it nearly perfectly. On held-out text most two-word contexts were never seen, so the trigram falls back to the near-uniform smoothed estimate. The bigram's one-word contexts were seen more often, so its counts transfer better. This is sparsity, or high variance.

</details>

4. In the tent/pack table, what would make P("is" | pack) exactly equal P("is" | tent)?

<details><summary>Answer</summary>

Identical embeddings for "tent" and "pack". The logits are dot products of the same output rows with the input vector, so equal vectors give equal logits and equal probabilities. Close vectors give close probabilities, which is the mechanism that lets a neural model generalize.

</details>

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
- **Multiplying raw probabilities.** The product of a few hundred small probabilities underflows to 0.0. Sum log probabilities instead, as `perplexity()` does.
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
