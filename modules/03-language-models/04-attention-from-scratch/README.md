# 03.04 — Attention from Scratch
> Prerequisites: [03.03](../03-ngrams-to-neural-lm/README.md) | Time: 1 h 15 min | Requires: local
> Library versions: numpy 2.5.5, torch 2.15.0 (for the final check)

## Learning Objectives

You will be able to:

1. Explain queries, keys, and values, and what an attention weight means.
2. Implement scaled dot-product attention in NumPy and verify it against PyTorch.
3. Apply a causal mask so a language model only looks backward.
4. Explain, with measurements, why scores are divided by √dₖ.
5. Implement multi-head attention by splitting, attending, and concatenating.

## Connecting to What You Know

Attention is a **soft key-value lookup**. In a dict, a query matches exactly one key and
returns its value. In attention, every token's **query** is compared with every token's
**key**; the similarity scores become weights that sum to 1, and the result is a
weighted average of all the **values**. It's a differentiable "SELECT weighted_avg(value)
FROM tokens ORDER BY similarity(query, key)" that runs for every token at once.

## The Big Idea (Plain English)

When you read "the stove valve is leaking gas", understanding "leaking" means glancing back at
"valve" (what is leaking?) and "stove" (what kind of valve?). Attention lets every word decide
how much to look at every other word, and then blends in information from the words it chose.
Several "heads" do this in parallel, each free to look for a different kind of relationship.

Picture the six words as six people at a meeting. Each person carries three cards. A
**question card** says what they need to know ("leaking" asks: what thing is leaking?). A
**name badge** says what they can offer ("valve" offers: I am a physical part). A **notes
card** holds the information they will hand over if asked. To update their understanding,
"leaking" reads every badge in the room and scores how well each one answers its question.
It then splits a fixed budget of 100% attention across the people according to those scores,
say 60% to "valve", 30% to "stove", and 10% to everyone else, and collects that mix of their
notes. Everyone does this at the same time.

Two rules complete the picture. In a language model, a person may only consult people who
spoke *before* them, because when predicting the next word the future is not known yet; that
is the causal mask. And the meeting runs several rounds in parallel with different question
cards (one round about "what object?", another about "what came just before me?"); those are
the heads.

Where the analogy breaks down: the cards are not words or rules that anyone wrote. They are
vectors of numbers produced by multiplying each word's vector by learned matrices, and their
"meaning" exists only because training found it useful. Nobody chooses; the scores are just
dot products. And each person never picks one helper: they always receive a blend of
everyone's notes, weighted by the scores.

## Where You've Seen This

Attention is the core operation of every Transformer: GPT, Claude, Llama, BERT, and the
embedding model from 03.02. When a model resolves "it" to the right noun, copies an order ID
from earlier in the conversation, or follows an instruction at the top of a long prompt, it
uses attention. Its cost is also why context windows have limits (see below).

## How It Actually Works

### The problem: a word's meaning depends on other words, at any distance

The neural bigram in 03.03 predicts the next word from one previous word's vector. In "the
stove valve is leaking gas", the vector for "leaking" is the same whatever is leaking, and the
model cannot see "valve" three positions back. We need each token's vector to absorb
information from the other tokens in the text, and to choose *which* ones based on content,
not on fixed positions.

The obvious fixes each break something. Concatenating the last 5 word vectors and feeding them
to a linear layer (a neural 6-gram) still has a hard window, and it learns separate weights for
"one word back" and "four words back", so a pattern learned at one distance does not transfer
to another. Reading the text one token at a time while carrying a running summary (a
recurrent network) has no hard window, but it must process token 1 before token 2, so it
cannot use parallel hardware well, and information from far back fades as the summary is
overwritten. **Attention** lets every token look directly at every other token in one step,
with weights computed from the tokens' contents, and all positions computed in parallel.

### Intuition, built step by step

**Step 1: an exact lookup.** In a Python dict, `d[query]` compares the query with each key,
finds the one that is equal, and returns its value. Equality is all or nothing.

**Step 2: a fuzzy match score.** Replace "equal?" with "how similar?". If queries and keys are
vectors, the dot product (03.02) gives a number that is large when they point the same way. Now
every key gets a score, not just the matching one.

**Step 3: scores to weights.** Softmax (02.04) turns a row of scores into positive weights that
sum to 1. The best match gets the largest share, but everyone gets something.

**Step 4: blend the values.** Return the weighted average of all the values. If one key matched
far better than the others, this is nearly the exact lookup from step 1. If several matched,
the result mixes them. Every step is differentiable, so gradient descent can train it.

**Step 5: let each token play three roles.** Each token supplies a query, a key, and a value,
computed from its own vector by three different learned matrices. The same token can then ask
for one thing ("which noun am I about?") while advertising another ("I am a noun").

**Step 6: hide the future.** For next-token prediction, token t must not see tokens after t.
Force those weights to 0.

### Precise definition

Shapes and symbols (rows are tokens):

- n: the number of tokens. d_model: the length of each token's vector (16 in `main.py`).
- X: the token vectors, shape (n, d_model). Row i is token i.
- W_Q, W_K: learned matrices of shape (d_model, d_k). W_V: shape (d_model, d_v). d_k is the query/key length, d_v the value length.
- Q = X W_Q, shape (n, d_k): one **query** per token, "what am I looking for?".
- K = X W_K, shape (n, d_k): one **key** per token, "what do I contain?".
- V = X W_V, shape (n, d_v): one **value** per token, "what do I pass on?".

The formula, called **scaled dot-product attention**:

Attention(Q, K, V) = softmax( Q Kᵀ / √dₖ ) V

Read it in four parts:

1. **Scores:** S = Q Kᵀ, shape (n, n). Kᵀ is K transposed (rows and columns swapped), so entry S[i][j] = qᵢ · kⱼ, the dot product of token i's query with token j's key.
2. **Scaling:** divide every score by √dₖ, the square root of the key length. The reason is below.
3. **Mask (optional):** set S[i][j] = −∞ wherever token i may not look at token j. For a **causal mask**, that is every j > i.
4. **Weights and output:** A = softmax of each row of S, shape (n, n); each row is non-negative and sums to 1, and e^(−∞) = 0 makes masked weights exactly 0. Output = A V, shape (n, d_v). Row i of the output is Σⱼ A[i][j] · vⱼ, a weighted average of all value vectors.

**Why a dot product measures match.** q · k = ‖q‖ ‖k‖ cos(θ). It is large when the query and
key point the same way and are long, near 0 when they are unrelated, and negative when they
point apart. Because W_Q and W_K are learned separately, training can arrange that the query
of "leaking" points in the same direction as the keys of nouns that can leak, even though
the raw word vectors of "leaking" and "valve" are not similar at all.

```mermaid
flowchart LR
    X["x: (n, d)"] --> Q["Q = x W_Q"]
    X --> K["K = x W_K"]
    X --> V["V = x W_V"]
    Q --> S["scores = Q K^T / sqrt(d_k): (n, n)"]
    K --> S
    S --> M["mask future positions -> -inf"]
    M --> W["softmax per row: weights (n, n)"]
    W --> O["out = weights V: (n, d)"]
    V --> O
```

*What to notice:* the (n × n) score table. Doubling the context length quadruples it, which is
the main reason long contexts are expensive.

### Worked example by hand: three tokens, 2-d vectors

Take three tokens, "the", "valve", "leaks", with made-up 2-d vectors (d_model = d_k = d_v = 2)
and small weight matrices. A row vector times a 2 × 2 matrix gives
[a, b] · [[p, q], [r, s]] = [a·p + b·r, a·q + b·s].

| token | x |
|---|---|
| the | [1, 0] |
| valve | [0, 1] |
| leaks | [1, 1] |

W_Q = [[1, 1], [0, 1]], W_K = [[1, 0], [1, 1]], W_V = [[1, 0], [0, 2]]
(each written as a list of rows).

**1. Project.** For "leaks", q = [1, 1] · W_Q = [1·1 + 1·0, 1·1 + 1·1] = [1, 2]. The same
arithmetic for every token and matrix gives:

| token | q = x W_Q | k = x W_K | v = x W_V |
|---|---|---|---|
| the | [1, 1] | [1, 0] | [1, 0] |
| valve | [0, 1] | [1, 1] | [0, 2] |
| leaks | [1, 2] | [2, 1] | [1, 2] |

**2. Scores S = Q Kᵀ.** Each entry is a query dotted with a key. For example, row "leaks",
column "valve" is [1, 2] · [1, 1] = 1 + 2 = 3.

| query \ key | the | valve | leaks |
|---|---|---|---|
| the | 1 | 2 | 3 |
| valve | 0 | 1 | 1 |
| leaks | 1 | 3 | 4 |

**3. Scale.** d_k = 2, so divide by √2 = 1.414:

| query \ key | the | valve | leaks |
|---|---|---|---|
| the | 0.707 | 1.414 | 2.121 |
| valve | 0.000 | 0.707 | 0.707 |
| leaks | 0.707 | 2.121 | 2.828 |

Without a mask, softmax of the first row is: e^0.707 = 2.028, e^1.414 = 4.113,
e^2.121 = 8.342, sum 14.483, weights [0.140, 0.284, 0.576]. "the" would look mostly at
"leaks", a token that comes after it. A language model must not do that.

**4. Causal mask.** Replace every score above the diagonal with −∞:

| query \ key | the | valve | leaks |
|---|---|---|---|
| the | 0.707 | −∞ | −∞ |
| valve | 0.000 | 0.707 | −∞ |
| leaks | 0.707 | 2.121 | 2.828 |

**5. Softmax per row.** Exponentiate each entry (e^(−∞) = 0), then divide by the row sum.

| query | e^score | row sum | weights (the, valve, leaks) |
|---|---|---|---|
| the | 2.028, 0, 0 | 2.028 | 1.000, 0.000, 0.000 |
| valve | 1.000, 2.028, 0 | 3.028 | 0.330, 0.670, 0.000 |
| leaks | 2.028, 8.342, 16.919 | 27.289 | 0.074, 0.306, 0.620 |

Every row sums to 1, and the table is lower-triangular, the same shape as step 3's 6 × 6
table. (`softmax()` in `main.py` subtracts each row's maximum before exponentiating. That
changes no weight, because the factor e^(−max) cancels in the division, but it keeps e^x from
overflowing for large scores.)

**6. Weighted sum of values.** Output row i = Σⱼ weight[i][j] · vⱼ.

- the: 1.000 · [1, 0] = [1.000, 0.000]
- valve: 0.330 · [1, 0] + 0.670 · [0, 2] = [0.330, 1.340]
- leaks: 0.074 · [1, 0] + 0.306 · [0, 2] + 0.620 · [1, 2] = [0.074 + 0.620, 0.612 + 1.240] = [0.694, 1.852]

(With unrounded weights the last number is 1.851.) "the" can only see itself, so its output
is its own value. "leaks" now carries a blend of all three tokens' values, weighted toward
itself and "valve". That new vector is what the next layer works with.

### Why divide by √dₖ: a variance argument

Suppose the entries of q and k are independent random numbers with mean 0 and variance 1,
which is roughly how a freshly initialized network starts. Each product qᵢkᵢ then has mean 0 and
variance 1. A score q · k adds dₖ such products, and the variances of independent terms add,
so the score has variance dₖ and standard deviation √dₖ:

| dₖ | expected score std, √dₖ | measured in step 4 (36 scores) |
|---|---|---|
| 16 | 4 | 3.2 |
| 256 | 16 | 15.6 |
| 4,096 | 64 | 62.3 |

Large scores break softmax. Scores [2, 1, 0] give weights [0.665, 0.245, 0.090], an entropy of
1.20 bits (**entropy** measures spread: log₂ of the number of tokens for a uniform row, 0 when
all weight is on one token). Multiply the same scores by 8, as happens when dₖ grows 64-fold:
[16, 8, 0] gives [0.9997, 0.0003, 0.0000], an entropy of 0.004 bits. Softmax has become a hard
argmax. The gradient of a softmax weight p with respect to its own score is p(1 − p): 0.665 ×
0.335 = 0.223 in the first case, 0.9997 × 0.0003 ≈ 0.0003 in the second. With gradients that
small, the attention weights barely learn.

Dividing by √dₖ puts the score variance back to 1 for any dₖ. Step 4 measured the effect:

| dₖ | score std | entropy, unscaled | entropy, scaled |
|---|---|---|---|
| 16 | 3.2 | 0.79 bits | 2.24 bits |
| 256 | 15.6 | 0.15 bits | 2.20 bits |
| 4,096 | 62.3 | 0.00 bits | 2.14 bits |

Uniform attention over 6 tokens is 2.58 bits. Dividing by √dₖ keeps the attention spread out
whatever the dimension.

### Multiple heads

One attention computes one set of weights per token, so it can follow one kind of relationship
at a time. **Multi-head attention** splits the vector into h smaller pieces and runs h
independent attentions, called **heads**, side by side. In `main.py`, d_model = 16 and h = 4,
so each head has d_head = 16 / 4 = 4 dimensions:

| step | operation | shape |
|---|---|---|
| 1 | Q = X W_Q (and K, V the same way) | (6, 16) |
| 2 | reshape: cut each row into 4 chunks of 4 | (6, 4, 4) |
| 3 | transpose: put the head axis first | (4, 6, 4) |
| 4 | attention in every head at once | weights (4, 6, 6), output (4, 6, 4) |
| 5 | transpose back and reshape: concatenate the heads | (6, 16) |
| 6 | multiply by W_O, shape (16, 16), to mix the heads | (6, 16) |

```mermaid
flowchart LR
    X["X (6, 16)"] --> P["Q, K, V: (6, 16) each"]
    P --> H1["head 1: (6, 4)"]
    P --> H2["head 2: (6, 4)"]
    P --> H3["head 3: (6, 4)"]
    P --> H4["head 4: (6, 4)"]
    H1 --> C["concatenate: (6, 16)"]
    H2 --> C
    H3 --> C
    H4 --> C
    C --> O["x W_O: (6, 16)"]
```

*What to notice:* the heads run independently on separate slices, and only W_O mixes their
results back together.

The cost is about the same as one full-width attention: computing scores takes 4 heads ×
6 × 6 × 4 = 576 multiplications, the same as 6 × 6 × 16 = 576 for a single head. What changes
is that each head has its own weights, so each can specialize (one tracks the previous word,
another the subject of the sentence). With random weights the heads already differ: for
"leaking", two heads looked most at "valve" and two at "stove". Training gives them
consistent roles.

### Self-attention and cross-attention

In **self-attention**, Q, K, and V all come from the same sequence, as in everything above. In
**cross-attention**, the queries come from one sequence and the keys and values from another.
A translation model's decoder, for instance, uses cross-attention so that each output word can
look at the input sentence. With n queries and m keys, the score table has shape (n, m)
instead of (n, n). Chat LLMs of the GPT style use only causal self-attention.

### The cost grows with the square of the length

The score table has n × n entries per head per layer. For n = 1,000 that is 1,000,000 entries.
For a 128,000-token context it is 16,384,000,000, which at 2 bytes per number would be 32.8 GB
for *one* head in *one* layer if it were stored. Doubling the context quadruples the work. This
is why context windows have limits, and why production kernels such as FlashAttention compute
the same result in tiles without ever storing the full table.

### Why it is designed this way

- **Attention instead of recurrence:** every token reaches every earlier token in one step, and all positions are computed at once on parallel hardware. A recurrent network needs n sequential steps and passes far-back information through every intermediate state.
- **Separate W_Q and W_K:** if queries and keys were the same, the score of i with j would equal the score of j with i, and every token would match itself strongly (q · q is a squared length, always ≥ 0). Separate matrices let "leaking looks for valve" differ from "valve looks for leaking" (Experiment 1).
- **Softmax instead of picking the best key:** a hard argmax has zero gradient almost everywhere, so it cannot be trained by gradient descent. Softmax is a smooth version that still concentrates on strong matches.
- **Masking with −∞ before the softmax:** it removes future tokens and keeps every row summing to 1. Zeroing weights afterward would not.

Attention has one blind spot by construction: nothing in the formula depends on position.
Without a mask, shuffle the tokens and each token's output is the same, just in a new order. Transformers
therefore add position information to the token vectors (03.05).

### Variants and related ideas

- **Grouped-query and multi-query attention** share one set of keys and values across several query heads. That shrinks the memory needed to keep past keys and values during generation.
- **Sliding-window attention** lets each token attend only to the last w tokens, so cost grows as n × w instead of n².
- **Sparse and linear attention** approximate the full table to cut the quadratic cost, usually with some loss in quality.
- **FlashAttention** and PyTorch's `scaled_dot_product_attention` compute exactly the same math faster; step 6 matches it to 6.7e-16.
- **The KV cache:** during generation, keys and values of earlier tokens do not change, so they are stored and reused, and each new token only computes its own query row (03.06 measures its size).

### Failure modes and limits

- **Saturated softmax:** without √dₖ scaling, or with very large weights, attention collapses onto one token and stops learning (step 4).
- **Fully masked rows:** if every key in a row is masked (for example a padding token that may see nothing), every score is −∞, the softmax computes 0 / 0, and the result is NaN. Production code makes sure each row can see at least one key.
- **Quadratic cost:** long inputs cost memory and time, and the bill grows faster than the input.
- **Long-context use is uneven:** models use information in the middle of very long prompts less reliably than at the start and end (04.07).
- **Weights are not explanations:** a high weight shows where information flowed in one layer, not why the model produced its final answer.

### Check your understanding

1. In the worked example, the query of "valve" is [0, 1]. Without the mask, what are its scaled scores and weights over (the, valve, leaks)?

<details><summary>Answer</summary>

Raw scores [0, 1, 1], scaled [0, 0.707, 0.707]. Exponentials 1.000, 2.028, 2.028, sum 5.056. Weights [0.198, 0.401, 0.401]. The mask then removes "leaks" and renormalizes to [0.330, 0.670, 0].

</details>

2. Why do we add −∞ to the scores instead of multiplying the weights by 0 after the softmax?

<details><summary>Answer</summary>

e^(−∞) = 0, so masked positions get weight exactly 0 *and* the remaining weights are divided by a sum that excludes them, so each row still sums to 1. Zeroing after the softmax leaves rows that sum to less than 1, so the output shrinks and is no longer a weighted average.

</details>

3. dₖ goes from 64 to 1,024. By how much does the standard deviation of unscaled scores grow, and what happens to the attention if you forget to scale?

<details><summary>Answer</summary>

The variance grows 16-fold (1,024 / 64), so the standard deviation grows √16 = 4-fold. Larger score gaps push softmax toward putting almost all weight on one token, entropy drops toward 0, and the gradients p(1 − p) become tiny, so learning stalls.

</details>

4. With d_model = 512 and 8 heads, what are the shapes of the per-head Q and of the per-head weight table for a 100-token input?

<details><summary>Answer</summary>

d_head = 512 / 8 = 64. Per-head Q after the split is (8, 100, 64): 8 heads, 100 tokens, 64 numbers each. The weight table is (8, 100, 100): one 100 × 100 table per head.

</details>

5. A colleague's context grows from 8,000 to 32,000 tokens. Roughly how much more work does the attention score table need?

<details><summary>Answer</summary>

The length grows 4-fold, so n² grows 16-fold: 32,000² / 8,000² = 16. Everything else in the layer (projections, the feed-forward part in 03.05) grows only 4-fold.

</details>

## Code Walkthrough

- `attention()` works for 2-D (n, d) or batched 3-D (heads, n, d) inputs, because `np.swapaxes(k, -1, -2)` transposes only the last two axes.
- `np.where(mask, scores, -np.inf)` applies the mask, and `softmax` subtracts each row's max for stability (02.04's exercise).
- `multi_head()` reshapes (n, d) → (n, heads, d_head) → (heads, n, d_head), runs attention per head, and reverses the reshape.
- Step 6 calls `torch.nn.functional.scaled_dot_product_attention` (the optimized production kernel) with a boolean mask. The NumPy result matches to 7×10⁻¹⁶.

## Run It

```bash
uv run python modules/03-language-models/04-attention-from-scratch/main.py
```

Output (captured in CI; trimmed):

```text
[Step 3] Causal mask: a language model may only look backwards
------------------------------------------------------------------------
  query \ key  the   stove  valve  is    leaking  gas
  -----------  ----  -----  -----  ----  -------  ----
  the          1.00  0.00   0.00   0.00  0.00     0.00
  stove        0.54  0.46   0.00   0.00  0.00     0.00
  valve        0.17  0.42   0.41   0.00  0.00     0.00
  is           0.16  0.06   0.44   0.34  0.00     0.00
  leaking      0.23  0.33   0.20   0.04  0.19     0.00
  gas          0.05  0.05   0.22   0.01  0.61     0.04

[Step 4] Why divide by sqrt(d_k)?
------------------------------------------------------------------------
  d_k   score std  entropy unscaled (bits)  entropy scaled (bits)
  ----  ---------  -----------------------  ---------------------
  16    3.2        0.79                     2.24
  256   15.6       0.15                     2.20
  4096  62.3       0.00                     2.14
  Uniform attention over 6 tokens = 2.58 bits. Unscaled scores grow with d,
  softmax saturates onto one token, and gradients through it vanish.

[Step 5] Multi-head attention: 4 heads of size 4
------------------------------------------------------------------------
  per-head weights shape       (4, 6, 6)
  output shape                 (6, 16)
  what 'leaking' attends to most, per head ['valve', 'stove', 'stove', 'valve']

[Step 6] Check against PyTorch
------------------------------------------------------------------------
  max |numpy - torch|          6.7e-16
```

The embeddings and weights here are random, so the specific attention patterns carry no
meaning yet. 03.05 trains them.

## Experiment

1. Set `w_q = w_k` (the same matrix). What does the attention matrix's diagonal look like, and why?
2. Remove the `/ np.sqrt(d_k)` in `attention()` and set `D_MODEL = 512`. Print the weights.
3. Time `attention` for n = 256, 1,024, and 4,096 tokens with d = 64. Does time grow linearly or quadratically?
4. Make two tokens identical (copy row 1 of `x` into row 3). How do their attention rows compare?

## Exercises

Open `exercises.py`.

1. **Easy:** `causal_mask(n)`.
2. **Medium:** `scaled_dot_product_attention(q, k, v, mask)`: masked weights must be exactly 0, and large scores must not overflow.
3. **Hard:** `multi_head_attention(x, w_q, w_k, w_v, w_o, heads)`: split, attend, and concatenate in the right order.

```bash
uv run pytest modules/03-language-models/04-attention-from-scratch --target=exercises
```

## Common Pitfalls

- **Masking after the softmax.** Zeroing weights afterward leaves rows that don't sum to 1. Mask scores with −∞ *before* the softmax.
- **Transposing the wrong axes in batched code.** Use `swapaxes(-1, -2)` or `.transpose(-2, -1)`, not `.T`, which reverses all axes.
- **Head reshape order.** Reshape to (n, heads, d_head) and *then* transpose. Reshaping directly to (heads, n, d_head) scrambles tokens across heads.
- **Rows with every position masked.** A row of all −∞ makes softmax compute 0 / 0 and return NaN, which then spreads through every later layer. If NaNs appear, check the masks for padding tokens first.
- **Treating attention weights as explanations.** High attention doesn't prove a token caused an output; interpretability research shows it's only part of the story.

## Industry Reality Check

- **Established:** scaled dot-product, multi-head, causal self-attention is the core of every production LLM. Optimized kernels (FlashAttention, PyTorch SDPA) compute the same math faster and with less memory.
- **Emerging:** variants that cut the quadratic cost or the memory for long contexts, such as grouped-query attention (sharing keys and values across heads), sliding-window attention, and hybrids with state-space layers.
- **Likely hype:** "infinite context." Even with efficient attention, models use information in the middle of very long prompts less reliably than at the ends (04.07 measures this).

## Key Takeaways

- Attention is a soft lookup: each query scores every key, softmax turns the scores into weights, and the output is a weighted sum of values.
- A causal mask (−∞ before softmax) restricts a language model to past tokens.
- Dividing by √dₖ keeps softmax from saturating as the dimension grows.
- Multi-head attention runs several smaller attentions in parallel and concatenates them.
- The (n × n) score table is why cost grows quadratically with context length.

## Go Deeper

- 📄 **Attention Is All You Need**, Vaswani et al., 2017 (Advanced). The original Transformer paper; section 3.2 defines exactly what you implemented. [arxiv.org](https://arxiv.org/abs/1706.03762)
- 📄 **The Illustrated Transformer**, Jay Alammar (Beginner). The clearest visual walkthrough of queries, keys, values, and heads. [jalammar.github.io](https://jalammar.github.io/illustrated-transformer/)
- 🎥 **Attention in transformers, step-by-step**, 3Blue1Brown (Beginner). A visual explanation of what attention computes and why. [youtube.com](https://www.youtube.com/watch?v=eMlx5fFNoYc)

## Next

[03.05 — The Transformer Architecture End-to-End](../05-transformer-architecture/README.md)
