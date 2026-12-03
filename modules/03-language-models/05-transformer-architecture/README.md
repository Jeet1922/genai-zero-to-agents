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

## The Big Idea (Plain English)

Picture a meeting where everyone has a note card. In each round, people listen to the others
(attention) and then think quietly on their own (feed-forward), then update their card. After a
few rounds, each card holds a much richer understanding of the whole discussion. The last card
is used to guess what will be said next.

## Where You've Seen This

GPT-style chat models (Llama, Claude, GPT, Qwen, SmolLM2 in 03.06) are decoder-only
Transformers like this one, with billions instead of 106,417 parameters. Embedding models and
classifiers often use encoder-only Transformers (BERT style). Translation systems
traditionally used encoder-decoder models.

## How It Actually Works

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

- **Token embedding:** a learned lookup table, vocab × d (03.03).
- **Positional encoding:** attention itself ignores order ("dog bites man" = "man bites dog"). Adding a position-dependent vector fixes that. Sinusoidal encodings (the original paper's) use waves of different frequencies: PE[p, 2i] = sin(p / 10000^(2i/d)) and PE[p, 2i+1] = cos(...). Most modern LLMs use rotary encodings (RoPE), which rotate queries and keys by position. Same purpose, better at long range.
- **Attention:** 03.04, causal.
- **Feed-forward network:** two linear layers with a nonlinearity, applied to each position separately. Most of a large model's parameters live here; it's thought to store much of the model's "knowledge".
- **Residual connections:** `x = x + sublayer(x)`. Gradients flow straight through the additions, which is what makes deep stacks trainable.
- **LayerNorm:** rescales each token's vector to zero mean and unit variance (with a learned scale and shift). Here it's applied *before* each sublayer (pre-norm), the modern default because it trains more stably.

### Encoder vs. decoder

| | Attention | Trained to | Used for |
|---|---|---|---|
| Encoder-only (BERT) | bidirectional (no mask) | fill in masked words | embeddings, classification |
| Decoder-only (GPT) | causal | predict the next token | chat, generation (this lesson) |
| Encoder-decoder (T5) | encoder bidirectional + decoder causal, attending to the encoder | map input text to output text | translation, summarization |

### Training

Take random 64-character windows. The target is the same window shifted one character right,
so one forward pass yields 64 training examples, one per position, thanks to the causal mask.
The loss falls from 4.08 (about ln 49 = 3.89, a uniform guess over 49 characters) to about
0.15 in 1,500 steps.

The corpus is only 4 KB, so the model memorizes it. Its sample begins with a word-for-word copy
of the guide ("A tent is a small house that you carry on your back…") and then drifts into
invented words ("A remit topts…"). With far more text the same code learns general patterns
instead, which is Karpathy's nanoGPT in a nutshell.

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
- **Generating past the context window.** Crop to the last `BLOCK` tokens, as `generate()` does.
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
