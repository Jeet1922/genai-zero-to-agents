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

## Where You've Seen This

Attention is the core operation of every Transformer: GPT, Claude, Llama, BERT, and the
embedding model from 03.02. When a model resolves "it" to the right noun, copies an order ID
from earlier in the conversation, or follows an instruction at the top of a long prompt, it
uses attention. Its cost is also why context windows have limits (see below).

## How It Actually Works

### The formula

Attention(Q, K, V) = softmax( Q Kᵀ / √dₖ ) V

- Each token's vector x is projected three ways: q = x·W_Q (what am I looking for?), k = x·W_K (what do I contain?), v = x·W_V (what do I pass on?). The W matrices are learned.
- Q Kᵀ is an (n × n) table of dot products, one score for every (query, key) pair.
- Softmax turns each row into weights that sum to 1.
- Multiplying by V gives each token a new vector: a blend of the values it attended to.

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

### The causal mask

A language model predicts token t from tokens before t only. Setting future scores to −∞ before
the softmax makes their weights exactly 0. In step 3 the weight matrix becomes lower-triangular:
"the" can only attend to itself, and "gas" can attend to all six.

### Why √dₖ

Each score is a sum of dₖ products, so its spread grows like √dₖ. Large scores push softmax
toward one-hot (all weight on one token), where the gradient is nearly zero and learning stalls.

| dₖ | score std | entropy, unscaled | entropy, scaled |
|---|---|---|---|
| 16 | 3.2 | 0.79 bits | 2.24 bits |
| 256 | 15.6 | 0.15 bits | 2.20 bits |
| 4,096 | 62.3 | 0.00 bits | 2.14 bits |

Uniform attention over 6 tokens is 2.58 bits. Dividing by √dₖ keeps the attention spread out
whatever the dimension.

### Multiple heads

Split d = 16 into 4 heads of 4 dimensions, run attention independently in each, concatenate,
and apply an output matrix W_O. Each head can specialize (one tracks the previous word, another
the subject of the sentence). With random weights the heads already differ: for "leaking", two
heads looked most at "valve" and two at "stove". Training gives them consistent roles.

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
