# 03.05 — The Transformer Architecture End-to-End
> Prerequisites: [03.04](../04-attention-from-scratch/README.md) | Time: 1 h 30 min | Requires: local (about 40 s of CPU training)
> Library versions: torch 2.15.0 (CPU)

## Learning Objectives

You will be able to:

1. Name every component of a decoder-only Transformer and say what each does.
2. Explain positional encoding, residual connections, and layer normalization.
3. Compare encoder-only, decoder-only, and encoder-decoder architectures and their uses.
4. Build, train, and sample from a small GPT-style model, and trace tensor shapes through it.
5. Verify that causal masking really prevents a model from seeing future tokens.

## Connecting to What You Know

A Transformer is a stack of identical blocks, each a two-stage pipeline with a bypass:
attention (tokens exchange information), then a feed-forward network (each token is processed
on its own). Each stage adds its result to its input (a **residual connection**), so a block
refines the representation instead of replacing it, like middleware that annotates a request
and passes it on. Depth is just more of the same block.

Three more parallels help:

- **Position encoding is a sequence number on a message.** Attention treats its inputs like an
  unordered set of messages. Adding a position vector to each token is like stamping a
  sequence number on each message in a queue, so a consumer can tell which came first.
- **Layer normalization is input normalization.** You normalize units and ranges before feeding
  values into a scoring function so that one oversized field does not dominate. LayerNorm does
  the same to each token's vector before every sub-step.
- **The causal mask is a read-only view of the past.** Each position may read the rows above
  it in a log, never the rows below. That rule is what lets one training pass grade every
  position at once.

## The Big Idea (Plain English)

Picture a meeting where everyone sits in a numbered seat and holds a note card. At the start,
each card holds only that person's word, plus their seat number so everyone knows the order.
The meeting runs in rounds. In each round, a person first **listens**: they look at the cards of
the people in earlier seats (never later ones) and copy down whatever seems relevant to their
own word. That is attention. Then they **think quietly** on their own for a moment and jot down
conclusions. That is the feed-forward step.

Two house rules keep the meeting sane. First, nobody rewrites their card from scratch; they
only add notes to it, so the original word is never lost (the residual connection). Second,
before each step everyone rewrites their notes at a standard size, so one loud card cannot
drown out the rest (layer normalization). After a few rounds, each card holds a rich summary of
the discussion so far. The card of the person in the last seat is used to guess the next word
that will be said.

The analogy breaks down in three places. Real people decide whom to listen to with intent; here
"relevance" is a dot product between learned vectors, and nobody understands anything. Every
person follows exactly the same rules in a given round (the same weights for every position),
while each round has its own rulebook (each layer has its own weights). And during training the
whole meeting happens in parallel: every seat makes its own next-word guess at the same time,
which is why training is fast.

## Where You've Seen This

GPT-style chat models (Llama, Claude, GPT, Qwen, SmolLM2 in 03.06) are decoder-only
Transformers like this one, with billions instead of 106,417 parameters. Embedding models and
classifiers often use encoder-only Transformers (BERT style). Translation systems
traditionally used encoder-decoder models.

## How It Actually Works

### The problem

03.04 built causal self-attention: each token gets a new vector that is a weighted mix of the
vectors of itself and the tokens before it. On its own, that is not yet a language model. Four
things are missing.

1. **No sense of order.** Attention scores every query against every key and adds up the
   weighted values. Shuffle the earlier tokens and you get the same terms added in a different
   order, so the same result. To the last token, "dog bites man" and "man bites dog" look
   identical.
2. **No per-token processing.** Attention moves information between positions. Apart from the
   softmax weights, the output is a linear mix of value vectors. A model also needs a step that
   transforms each token's vector with a nonlinear function, to compute new features from what
   it gathered.
3. **Deep stacks do not train.** One round of mixing is not enough for language; you want
   many layers. But if you chain 20 ordinary layers, the training signal fades to almost
   nothing on its way back to the first ones (you will see the numbers below).
4. **No output.** The final vectors must become one score per vocabulary item, so that the
   cross-entropy loss from 03.03 can grade them.

The **Transformer block**, a fixed recipe of attention, feed-forward network, residual
connections, and layer normalization, solves all four. The model is that block repeated L
times, with an embedding layer in front and an output layer behind.

### Intuition, built step by step

Start from 03.03's pipeline: token id → embedding lookup → scores over the vocabulary. Add one
idea at a time.

1. **Token embedding.** A learned table with one row of d numbers per vocabulary item. Row
   lookup turns each token id into a vector. Here d = 64 and the vocabulary has 49 characters,
   so the table is 49 × 64.
2. **Positional encoding.** Add a second vector that depends only on the position (0, 1, 2, …).
   Now the same character at position 3 and at position 40 starts from different vectors, and
   attention can tell order apart.
3. **Attention.** Each position gathers information from earlier positions (03.04). With
   several **heads**, each head works on a d/heads slice of the vector and can attend to
   different things, for example one to the previous character and one to the start of the word.
4. **Feed-forward network (FFN).** Each position, on its own, goes through a small two-layer
   network: widen to 4d numbers, apply a nonlinearity, shrink back to d. This is where the
   per-token "thinking" happens. In large models, most parameters live here.
5. **Residual connections.** Each of the two sub-steps adds its output to its input:
   x ← x + sublayer(x). A sub-step only has to learn a *correction*. If it has nothing useful to
   add, it can output roughly zero and the vector passes through unchanged.
6. **Layer normalization.** Before each sub-step, rescale the token's vector to mean 0 and
   variance 1. Without this, the numbers grow as residual additions pile up, and each layer
   would see inputs of a different size.
7. **Repeat and read out.** Stack L blocks. After the last one, apply a final LayerNorm and a
   linear layer from d to the vocabulary size. That gives the **logits**: one raw score per
   vocabulary item at every position.

### Precise definition

Symbols used below:

- n: number of tokens in the input (at most the **context length**, 64 here).
- d: model width, the length of each token's vector (64 here). Also called the hidden size.
- V: vocabulary size (49 here).
- L: number of blocks (2 here). h: number of attention heads (4 here).
- t_p: the token id at position p, for p = 0, 1, …, n − 1.
- E: the embedding table, shape V × d. E[t] is row t.
- PE: the positional table, shape (context length) × d.

**Input.** For every position p:

x_p = E[t_p] + PE[p]

The whole input x has shape (n, d), or (batch, n, d) for a batch.

**Sinusoidal positional encoding** (the original Transformer's choice, used in `main.py`). For
column pairs i = 0, 1, …, d/2 − 1:

PE[p, 2i] = sin(p / 10000^(2i/d))  and  PE[p, 2i+1] = cos(p / 10000^(2i/d))

Each pair of columns is a wave of a different frequency. The first pair changes quickly with
p, like the seconds hand of a clock; the last pair changes very slowly, like the hour hand.
Together the pairs give every position a unique pattern, with all values between −1 and 1.

**Layer normalization.** For one vector v of d numbers:

LN(v) = γ ⊙ (v − μ) / √(σ² + ε) + β

- μ is the mean of the d numbers in v, and σ² is their variance (the average squared
  distance from μ).
- ε is a tiny constant (1e-5) so you never divide by zero.
- γ (scale) and β (shift) are learned vectors of length d, initialized to all ones and all
  zeros. ⊙ means element-wise multiplication.

LayerNorm works on each token's vector separately, across its d features. It never mixes
different tokens.

**The block** (pre-norm, as in `Block.forward`):

a = x + Attention(LN₁(x))
y = a + FFN(LN₂(a))

**The feed-forward network**, applied to each position's vector v separately:

FFN(v) = W₂ · GELU(W₁ · v + b₁) + b₂

- W₁ has shape 4d × d and b₁ has length 4d: they widen the vector to 4d numbers.
- W₂ has shape d × 4d and b₂ has length d: they shrink it back to d numbers.
- **GELU** (Gaussian error linear unit) is the nonlinearity: GELU(u) = u · Φ(u), where Φ(u)
  is the probability that a standard normal random number is below u. It behaves like
  ReLU (02.04) with a smooth corner: large positive inputs pass almost unchanged, large
  negative inputs become almost 0.

| u | −2 | −1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| GELU(u) | −0.0455 | −0.1587 | 0 | 0.8413 | 1.9545 |

**The output.** After L blocks:

logits = LN_f(x) · W_headᵀ + b_head,  shape (n, V)

Row p of the logits scores every possible token at position p + 1.

```mermaid
flowchart TB
    IDS["token ids (batch, n)"] --> EMB["token embedding (batch, n, d)"]
    POS["positional encoding (n, d)"] --> ADD(("+"))
    EMB --> ADD
    ADD --> B1
    subgraph B1["Transformer block x L"]
        direction TB
        LN1[LayerNorm] --> ATT["causal multi-head self-attention"]
        ATT --> R1(("+ residual"))
        R1 --> LN2[LayerNorm]
        LN2 --> FF["feed-forward: Linear d->4d, GELU, Linear 4d->d"]
        FF --> R2(("+ residual"))
    end
    B1 --> LNF[final LayerNorm]
    LNF --> HEAD["Linear d -> vocab: logits (batch, n, vocab)"]
```

*What to notice:* the shape stays (batch, n, d) through every block. Only the last layer
changes it, to one score per vocabulary item for every position.

### Worked example by hand: one token through a block (d = 4)

Use a toy width of d = 4 so every number fits on a page. All values are rounded; you can check
each one with a calculator.

**Step 1: positional encodings for positions 0–2.** With d = 4 there are two column pairs.
For i = 0 the divisor is 10000^0 = 1; for i = 1 it is 10000^(2/4) = 100.

| position p | sin(p) | cos(p) | sin(p/100) | cos(p/100) |
|---|---|---|---|---|
| 0 | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 |

The first pair already looks different at every position. The second pair barely moves over
three positions; it only becomes informative over hundreds of positions.

**Step 2: embedding plus position.** Suppose the token at position 1 has the (made-up) learned
embedding [0.16, −0.54, 0.99, 1.00]. Add PE[1]:

x = [0.16 + 0.8415, −0.54 + 0.5403, 0.99 + 0.0100, 1.00 + 1.0000] ≈ [1.00, 0.00, 1.00, 2.00]

**Step 3: LayerNorm (γ = 1, β = 0, as at initialization).**

| quantity | value |
|---|---|
| mean μ | (1 + 0 + 1 + 2) / 4 = 1.0 |
| deviations v − μ | [0, −1, 0, 1] |
| squared deviations | [0, 1, 0, 1] |
| variance σ² | 2 / 4 = 0.5 |
| √(σ² + ε) | √0.50001 ≈ 0.7071 |
| LN(x) | [0, −1.414, 0, 1.414] |

The result has mean 0 and variance 1, whatever the size of the original numbers.

**Step 4: attention and the first residual.** The attention output depends on the other tokens
(03.04 computed it by hand), so take it as given: [0.2, 0.1, −0.3, 0.0]. The residual adds it
to x, not to the normalized vector:

a = [1.0 + 0.2, 0.0 + 0.1, 1.0 − 0.3, 2.0 + 0.0] = [1.2, 0.1, 0.7, 2.0]

**Step 5: second LayerNorm.** Mean = 4.0 / 4 = 1.0. Deviations [0.2, −0.9, −0.3, 1.0].
Squares [0.04, 0.81, 0.09, 1.00], sum 1.94, variance 0.485, √0.485 ≈ 0.6964.
LN₂(a) ≈ [0.287, −1.292, −0.431, 1.436].

**Step 6: the feed-forward network with GELU.** A real FFN widens to 4d = 16 units. To keep it
hand-sized, use 2 hidden units, zero biases, and simple weights:

- W₁ rows: [1, 0, 0, 1] and [0, 1, 0, 0]. Hidden values: 0.287 + 1.436 = 1.723, and −1.292.
- GELU: GELU(1.723) ≈ 1.650 and GELU(−1.292) ≈ −0.127. The positive value passes almost
  unchanged; the negative one is squashed toward 0.
- W₂ (4 × 2) rows: [0.5, 0], [0, 1], [0, 0], [−0.5, 0]. Output:
  [0.5 × 1.650, −0.127, 0, −0.5 × 1.650] = [0.825, −0.127, 0.000, −0.825].

**Step 7: the second residual.**

y = a + FFN = [1.2 + 0.825, 0.1 − 0.127, 0.7 + 0, 2.0 − 0.825] = [2.025, −0.027, 0.700, 1.175]

The vector that leaves the block has the same shape as the one that entered. It still contains
the original x, plus two corrections. The next block repeats steps 3–7 with its own weights.

**Step 8: counting a block's parameters.** Every `Linear(a, b)` in `main.py` has a × b weights
plus b biases. Each LayerNorm has d values of γ and d of β.

| component | formula | d = 4 | d = 64 |
|---|---|---|---|
| qkv: Linear(d, 3d) | 3d² + 3d | 60 | 12,480 |
| proj: Linear(d, d) | d² + d | 20 | 4,160 |
| FFN up: Linear(d, 4d) | 4d² + 4d | 80 | 16,640 |
| FFN down: Linear(4d, d) | 4d² + d | 68 | 16,448 |
| two LayerNorms | 4d | 16 | 256 |
| **block total** | **12d² + 13d** | **244** | **49,984** |

For the whole MiniGPT (V = 49, d = 64, L = 2): embedding 49 × 64 = 3,136; two blocks
2 × 49,984 = 99,968; final LayerNorm 128; output head 64 × 49 + 49 = 3,185. The sum is
106,417, exactly the number Step 1 of the run prints. The positional table is a buffer, not a
parameter, so it does not count. Two thirds of each block's weights (8d² of 12d²) are in the FFN.

### Why it is designed this way

#### Residual connections keep the gradient alive

Training adjusts each weight using the gradient of the loss (02.02), which backpropagation
(02.04) computes by multiplying local derivatives layer by layer, from the output back to the
input. Without residuals, the gradient reaching layer 1 is a product of L factors. If each
factor is about 0.5, then after 20 layers the signal is 0.5^20 ≈ 0.00000095: the early layers
effectively stop learning. Factors above 1 have the opposite problem and blow up.

With a residual, a layer computes y = x + f(x). Its local derivative is 1 + f′(x). Multiply
L of these together and expand the product: one of the terms is 1 × 1 × … × 1 = 1. That term is
a direct path from the loss to every layer that no sub-layer can shrink. The sub-layers add
their own contributions on top. This is why Transformers with dozens or over a hundred blocks
train at all.

#### Pre-norm vs. post-norm

The original 2017 Transformer used **post-norm**: x ← LN(x + sublayer(x)). The normalization
sits on the main path, so the gradient must pass through every LayerNorm on the way back. Deep
post-norm models need a careful learning-rate warm-up and still diverge easily. **Pre-norm**,
x ← x + sublayer(LN(x)), normalizes only the copy that goes into the sub-layer. The main path
from input to output is then a plain chain of additions, the clean residual path described
above. The price is that the vector's size grows with depth, which is why pre-norm models add
one final LayerNorm before the output head (`ln_f` in `main.py`).

#### Why positions are added, and why sinusoids

Alternatives were tried. A **learned positional embedding** (a second lookup table, one row per
position) works well but cannot represent positions longer than the table. Sinusoids need no
parameters, and for any fixed offset k, the encoding of position p + k is a fixed rotation of
the encoding of p in each column pair, which makes "k tokens back" an easy pattern for attention
to learn. Most modern LLMs use **rotary position embedding (RoPE)**: instead of adding a vector
to the input, it rotates the query and key vectors inside every attention layer by an angle
proportional to the position. The dot product between a query and a key then depends on their
distance, which helps on long contexts.

#### The causal training trick: one sequence, n training examples

The causal mask means position p only sees positions 0 to p. So the output at position p is a
fair prediction of token p + 1, and you can grade every position in the same forward pass.

```mermaid
flowchart LR
    subgraph IN["input window"]
        I0["C"] --- I1["h"] --- I2["o"] --- I3["o"]
    end
    subgraph TG["target = input shifted by one"]
        T0["h"] --- T1["o"] --- T2["o"] --- T3["s"]
    end
    I0 -.->|sees C| T0
    I1 -.->|sees Ch| T1
    I2 -.->|sees Cho| T2
    I3 -.->|sees Choo| T3
```

*What to notice:* four positions give four separate next-character questions, each answered
using only the characters to its left.

In `main.py`, one window of 64 characters gives 64 predictions, and a batch of 32 windows gives
32 × 64 = 2,048 graded predictions per step. Over 1,500 steps that is about 3 million. Without
the mask, every position could see its own answer and the model would learn to copy instead of
predict. Step 3 of the run checks the mask: changing token 40 changes nothing at positions 0–39
(0.0e+00) and changes later positions by up to 2.02.

#### Why the feed-forward network is wide

Attention decides *where* to read from; the FFN decides *what to compute* from it. A wider
hidden layer gives each position more features to test for. The 4× ratio is a convention from
the original paper that has held up; many recent models use a gated variant called SwiGLU with
a hidden size of about 2.7d, which keeps the parameter count similar.

### Encoder vs. decoder

The same block supports three architectures. The difference is the mask and the training task.

| | Attention | Trained to | Used for |
|---|---|---|---|
| Encoder-only (BERT) | bidirectional (no mask) | fill in masked words | embeddings, classification |
| Decoder-only (GPT) | causal | predict the next token | chat, generation (this lesson) |
| Encoder-decoder (T5) | encoder bidirectional + decoder causal, attending to the encoder | map input text to output text | translation, summarization |

An **encoder** lets every token see every other token, so its vectors are good summaries of the
whole input; that is why many embedding models (Module 05) are encoders. It cannot generate
text left to right, because during training every position could see the words it would have to
predict. A **decoder** is causal, so it can generate one token at a time. An
**encoder-decoder** adds **cross-attention**: the decoder's queries attend to the encoder's
output vectors, which fits tasks with a clear input and output. Decoder-only won for general
LLMs because one simple objective (next token) works on any text and handles input and output
as one sequence.

### What grows when models get bigger

The block design stays the same. Five numbers change (all ranges below are approximate and vary
by model):

- **Width d**: from 64 here to roughly 500–2,000 in small open models and roughly 4,000–16,000
  in large ones.
- **Depth L**: from 2 here to roughly 20–30 in small models and roughly 30–120 in large ones.
- **Heads h**: from 4 to dozens.
- **Context length**: from 64 here to thousands, or hundreds of thousands, of tokens.
- **Vocabulary V**: from 49 characters to tens of thousands or a few hundred thousand subword
  tokens (03.01).

Block parameters grow as about 12 × L × d². For example, d = 4,096 and L = 32 give
12 × 32 × 4,096² ≈ 6.4 billion parameters, the size range of the common "7B" open models.
Doubling d quadruples the parameters per block. Attention compute also grows with the square
of the context length, because every position scores every earlier position.

### Variants you will meet

- **RMSNorm**: LayerNorm without the mean subtraction and without β. Slightly cheaper, and
  common in recent open models.
- **Grouped-query attention**: several query heads share one key/value head, which shrinks the
  memory needed at generation time (03.06's KV cache).
- **Mixture of experts (MoE)**: the FFN is replaced by many FFNs ("experts") and a small router
  that sends each token to only a few of them. Total parameters grow; compute per token does not.
- **Weight tying**: the output head reuses the embedding table, saving V × d parameters.

### Training this lesson's model

Take random 64-character windows. The target is the same window shifted one character right,
so one forward pass yields 64 training examples, one per position, thanks to the causal mask.
The loss falls from 4.08 (about ln 49 = 3.89, a uniform guess over 49 characters) to about
0.15 in 1,500 steps.

The corpus is only 4 KB, so the model memorizes it. Its sample begins with a word-for-word copy
of the guide ("A tent is a small house that you carry on your back…") and then drifts into
invented words ("A remit topts…"). With far more text the same code learns general patterns
instead, which is Karpathy's nanoGPT in a nutshell.

### Failure modes and limits

- **Fixed context window.** The model has never seen a position beyond its context length. In
  `main.py` the positional table has 64 rows, so longer input must be cropped. Large models with
  RoPE can be stretched somewhat past their training length, but quality usually drops.
- **Quadratic attention cost.** Doubling the context quadruples attention work. Long-document
  tasks get slow and expensive.
- **Memorization on small data.** With 106,417 parameters and 4 KB of text, the model recites
  training text. A falling training loss does not prove that it generalizes; you need held-out
  text (02.06).
- **Training instability.** Deep models, especially post-norm ones or ones with too high a
  learning rate, can show sudden loss spikes or produce NaN (not-a-number) values. Pre-norm,
  learning-rate warm-up, and gradient clipping are the usual defenses.
- **Mask leaks.** If the mask is wrong, training loss looks excellent and generation is
  garbage. The Step 3 check (earlier positions unchanged by a later edit) is a cheap unit test.

### Check your understanding

1. Why does a Transformer without positional encoding treat "dog bites man" and "man bites dog"
   the same at the last position?

<details><summary>Answer</summary>

Attention computes a weighted sum over the earlier tokens, and the weights depend only on the
vectors' contents. Reordering the tokens reorders the terms of the sum but does not change it.
Adding a position-dependent vector makes the same word at different positions start from
different vectors, so order now affects the scores.

</details>

2. Compute the LayerNorm (γ = 1, β = 0, ignore ε) of [2, 4, 6, 8].

<details><summary>Answer</summary>

Mean 5. Deviations [−3, −1, 1, 3]. Squares [9, 1, 1, 9], variance 20 / 4 = 5, standard
deviation √5 ≈ 2.236. Result ≈ [−1.342, −0.447, 0.447, 1.342].

</details>

3. How many parameters does one block of `main.py`'s design have with d = 8?

<details><summary>Answer</summary>

12d² + 13d = 12 × 64 + 13 × 8 = 768 + 104 = 872.

</details>

4. A batch has 16 windows of 128 tokens. How many next-token predictions does one training step
   grade, and why is that possible?

<details><summary>Answer</summary>

16 × 128 = 2,048. The causal mask guarantees that the output at each position used only tokens
at or before it, so every position is a fair, separate prediction of the token that follows it.

</details>

5. Why does a pre-norm model need a final LayerNorm before the output head, while a post-norm
   model does not?

<details><summary>Answer</summary>

In pre-norm, the main residual path is never normalized: each block only adds to it, so its
size grows with depth. The final LayerNorm rescales it before the output layer. In post-norm,
every block already ends with a LayerNorm, so the output of the last block is normalized.

</details>

## Code Walkthrough

- `CausalSelfAttention` computes Q, K, and V with one `Linear(d, 3d)` and `split`s them, which is faster than three matrices. It reshapes to heads with `view`/`transpose`, then applies 03.04's math with `masked_fill(~mask, -inf)`.
- `Block.forward` is two lines: `x = x + attn(ln1(x))`, then `x + mlp(ln2(x))`.
- `MiniGPT` registers the positional table as a **buffer**: saved with the model, but not a trainable parameter.
- `generate()` crops input to the last 64 tokens (the context window), divides the last position's logits by the temperature (03.07), samples, and appends.
- Step 3 changes token 40 and checks that outputs at positions 0–39 are bit-for-bit identical (difference 0.0).

## Run It

```bash
uv run python modules/03-language-models/05-transformer-architecture/main.py
```

Output (captured in CI on CPU):

```text
[Step 1] The model
------------------------------------------------------------------------
  vocabulary (characters)      49
  context length / width / heads / layers 64 / 64 / 4 / 2
  parameters                   106,417

[Step 2] Shapes through one forward pass (batch 2, 64 tokens)
------------------------------------------------------------------------
  stage                              shape
  ---------------------------------  -----------
  token ids                          (2, 64)
  embeddings + positions             (2, 64, 64)
  after block 1                      (2, 64, 64)
  after block 2                      (2, 64, 64)
  logits (one score per vocab item)  (2, 64, 49)

[Step 3] Causality check: changing a later token never changes earlier outputs
------------------------------------------------------------------------
  max change at positions 0-39 0.0e+00
  max change at positions 40-63 2.02

[Step 4] Train for 1500 steps (next-character prediction)
------------------------------------------------------------------------
  step  loss
  ----  -----
  0     4.080
  300   0.709
  600   0.181
  900   0.162
  1200  0.134
  1500  0.156
  uniform-guess loss           3.892 = ln(vocab)
  training time                35.5 s on CPU

[Step 5] Sample text, one character at a time
------------------------------------------------------------------------
  Choosing a tent. A tent is a small house that you carry on your back. The lighter the tent, the more carefully you must pitch it. A remit topts are the backyard before you
```

## Experiment

1. Remove the positional encoding (`x = self.tok(ids)`). Train again. What happens to the loss and the samples?
2. Remove the residual connections (`x = self.attn(...)`) with `LAYERS = 6`. Does it still train?
3. Train on `data/support_tickets.csv` text instead (about 100 KB). Does the sample copy less and generalize more?
4. Count parameters per component (embedding, attention, MLP, head). Which dominates? Compare with exercise 1.

## Exercises

Open `exercises.py`.

1. **Easy:** `block_parameter_count(d)`: count a block's parameters by formula and check it against PyTorch.
2. **Medium:** `sinusoidal_positions(n, d)` in NumPy.
3. **Hard:** `layer_norm(x, gamma, beta)`, matching `torch.nn.LayerNorm`.

```bash
uv run pytest modules/03-language-models/05-transformer-architecture --target=exercises
```

## Common Pitfalls

- **Off-by-one targets.** Targets must be the inputs shifted by one. Without the shift the model learns to copy its input.
- **Forgetting the mask.** Training looks amazing (it can see the answer) and generation is garbage.
- **Generating past the context window.** Crop to the last `BLOCK` tokens, as `generate()` does. In `main.py`, an input longer than 64 tokens makes `self.pos[: ids.shape[1]]` too short and the addition fails with a shape error.
- **Adding the residual to the normalized vector.** The residual is `x + attn(ln1(x))`, not `ln1(x) + attn(ln1(x))`. The wrong version throws away the unnormalized signal every block and trains worse.
- **Normalizing over the wrong axis.** LayerNorm normalizes each token's d features (the last axis), not across tokens or across the batch.
- **Mistaking a memorized sample for intelligence.** On small data the model recites its training text.

## Industry Reality Check

- **Established:** the decoder-only Transformer with pre-norm, residuals, and multi-head attention is the architecture of essentially every production LLM.
- **Emerging:** mixture-of-experts feed-forward layers (only some experts run per token, so models have many parameters at lower cost), rotary positions, and hybrid attention/state-space designs.
- **Likely hype:** "a new architecture will replace Transformers next year." Alternatives exist and some are promising, but the Transformer has absorbed improvements rather than been replaced so far.

## Key Takeaways

- A decoder-only Transformer is: embeddings + positions → L × (attention + feed-forward, each with residual and LayerNorm) → vocabulary logits.
- Positional encodings give attention a sense of order.
- Residual connections and normalization make deep stacks trainable.
- One causal forward pass trains on every position at once.
- Encoders suit understanding tasks, decoders suit generation, and encoder-decoders suit mapping text to text.

## Go Deeper

- 🎥 **Let's build GPT: from scratch, in code, spelled out**, Andrej Karpathy (Intermediate). A two-hour build of exactly this model, then a bigger one. [youtube.com](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- 📘 **Build a Large Language Model (From Scratch)**, Sebastian Raschka, Manning 2024 (Intermediate). Book-length version of this lesson through pretraining and fine-tuning. [manning.com](https://www.manning.com/books/build-a-large-language-model-from-scratch)
- 📄 **The Annotated Transformer**, Harvard NLP (Advanced). The original paper, line by line, with runnable code. [nlp.seas.harvard.edu](https://nlp.seas.harvard.edu/annotated-transformer/)
- 📄 **The Illustrated GPT-2**, Jay Alammar (Beginner). Visual tour of a decoder-only model. [jalammar.github.io](https://jalammar.github.io/illustrated-gpt2/)

## Next

[03.06 — Running a Small Open Model Locally](../06-running-a-local-model/README.md)
