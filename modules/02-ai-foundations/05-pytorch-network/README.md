# 02.05 — The Same Network in PyTorch
> Prerequisites: [02.04](../04-neural-network-from-scratch/README.md) | Time: 1 h | Requires: local (GPU optional)
> Library versions: torch 2.15.0 (CPU build), scikit-learn 1.9.1

## Learning Objectives

You will be able to:

1. Create tensors, track gradients with `requires_grad`, and run `backward()`.
2. Show that autograd computes the same gradients as hand-written backprop.
3. Define models with `nn.Module` and `nn.Sequential`, and choose the right loss function.
4. Write the standard training loop: DataLoader, `zero_grad`, forward, loss, `backward`, `step`.
5. Switch between train and eval modes, run inference without gradients, and save and load weights.

## Connecting to What You Know

PyTorch is to 02.04 what a web framework is to hand-parsing HTTP: the same thing, with the
error-prone plumbing automated. **Autograd** records every operation on tensors that require
gradients into a graph as the code runs; `loss.backward()` walks that graph in reverse, applying
the chain rule. You write only the forward pass. `nn.Module` is a base class that tracks
parameters for you, and optimizers implement the update rule (plain SGD, Adam, ...).

Two more anchors:

- **The autograd graph is an audit log.** Every operation on a tracked tensor appends an entry:
  "this value was made by multiplying these two values". `backward()` replays the log in reverse
  order. Like an audit log, it costs memory while it exists, and it is thrown away after
  `backward()` finishes.
- **An optimizer is a strategy object behind an interface.** Every optimizer exposes
  `zero_grad()` and `step()`. Swapping SGD for Adam is dependency injection: the training loop
  does not change, only the object you construct.

**Version note:** this course installs the CPU-only PyTorch build on Linux and Windows (about
200 MB instead of several GB). Code is identical on GPU; `pick_device()` uses CUDA or Apple MPS
automatically when available. See `docs/troubleshooting.md` for GPU installs.

## The Big Idea (Plain English)

Think of a large spreadsheet. You type a few input numbers into cells, and other cells hold
formulas that refer to them: B1 = A1 × A2, C1 = B1 + A1, and so on, down to one final cell that
holds "how wrong the model is". The spreadsheet already knows which cell depends on which; it
has to, in order to recalculate when you edit something. In 02.04 you were the one who traced
those dependencies backwards by hand to ask "if I nudge this input cell, how much does the final
cell move?".

PyTorch is a spreadsheet that answers that question for you. As your code runs, it quietly
records the formula behind every value. When you call `backward()` on the final cell, it walks
the dependency chain from the end to the start and writes into each input cell the answer to
"how much does the final number move per unit change of me?". If a cell feeds two formulas, it
adds up both contributions. Then a separate helper, the optimizer, reads those answers and edits
the input cells a little in the direction that makes the final number smaller.

Where the analogy breaks down: a spreadsheet keeps its formulas permanently, while PyTorch
rebuilds the record from scratch every time the code runs, so ordinary `if` statements and loops
can change the shape of the computation from one step to the next. The cells are also whole
tensors (arrays with millions of numbers), not single values. And PyTorch does not erase the old
answers before writing new ones: it adds to them, which is why the training loop clears them
explicitly.

## Where You've Seen This

PyTorch is the dominant framework for research and for most open-weight LLMs; Hugging Face
`transformers` (03.06) is built on it, and so is the LoRA fine-tuning in Module 13. Every
production training script follows the loop in step 3: the 513-parameter tumor classifier here
and a 70-billion-parameter LLM have the same skeleton.

## How It Actually Works

### The problem

The 02.04 network needed a hand-derived `backward()`: five chain-rule steps, each a chance to
get a transpose or a mask wrong, plus a gradient check to prove it. That was for two layers. A
Transformer has dozens of layer types (attention, normalization, embeddings) stacked dozens of
times. Deriving and maintaining every backward pass by hand would be slow and fragile, and any
change to the forward pass would mean re-deriving the math. On top of that, 02.04 used plain
gradient descent over the full dataset for every step, which does not scale to data that does
not fit in memory and converges slowly.

PyTorch solves both problems. Autograd derives the backward pass from the forward code
automatically, and the `torch.optim` optimizers plus `DataLoader` give you mini-batch training
with better update rules.

### Intuition, built step by step

1. **A tensor is a NumPy array with two extras**: it can live on a GPU, and it can remember how
   it was computed. A **tensor** is PyTorch's n-dimensional array type.
2. **`requires_grad=True` turns on recording.** Every operation that uses such a tensor creates a
   node in a **computational graph**: a directed graph whose nodes are operations and whose edges
   carry tensors from one operation to the next.
3. **Each operation knows its local derivative.** Multiplication knows that ∂(a·b)/∂a = b; ReLU
   knows its mask. That is all an operation has to provide.
4. **`backward()` applies the chain rule over the graph** in reverse order, multiplying each
   incoming gradient by the local derivative and passing the result to the operation's inputs.
5. **Gradients accumulate.** A tensor used in two places receives two gradient contributions,
   which are added. The same rule means a second `backward()` call adds to the `.grad` left by
   the first, so the training loop must zero `.grad` before each step.
6. **The optimizer turns gradients into updates.** Plain SGD steps straight down the gradient;
   momentum and Adam remember past gradients to step more smoothly and adapt per parameter.
7. **Mini-batches** estimate the gradient from a few examples at a time: cheaper and noisier
   steps, many more of them.

### Autograd on a tiny expression, by hand

Take two scalar inputs a = 2 and b = −3, both with `requires_grad=True`, and compute:

- c = a × b
- d = c + a
- L = d²

```mermaid
flowchart LR
    A["a = 2"] --> MUL["c = a × b<br/>c = −6"]
    B["b = −3"] --> MUL
    MUL --> ADD["d = c + a<br/>d = −4"]
    A --> ADD
    ADD --> SQ["L = d²<br/>L = 16"]
```

*What to notice:* `a` has two outgoing edges, so it will receive two gradient contributions.

Forward values: c = 2 × (−3) = −6, d = −6 + 2 = −4, L = (−4)² = 16.

Backward, starting with ∂L/∂L = 1:

| node | local derivative | gradient arriving | result |
|---|---|---|---|
| L = d² | ∂L/∂d = 2d = −8 | 1 | ∂L/∂d = −8 |
| d = c + a | ∂d/∂c = 1, ∂d/∂a = 1 | −8 | to c: −8; to a: −8 |
| c = a × b | ∂c/∂a = b = −3, ∂c/∂b = a = 2 | −8 | to a: (−8)(−3) = 24; to b: (−8)(2) = −16 |

Accumulate at the leaves: a.grad = −8 + 24 = 16 and b.grad = −16.

Check directly: L = (ab + a)², so ∂L/∂a = 2(ab + a)(b + 1) = 2(−4)(−2) = 16 and
∂L/∂b = 2(ab + a)·a = 2(−4)(2) = −16. Both match.

If you now ran the forward pass and `backward()` again without clearing, a.grad would become
32 and b.grad −32: the new gradients are added to the old ones. That is the behavior
`optimizer.zero_grad()` exists to reset. Accumulation is deliberate, because it lets you sum
gradients over several small batches before one update when a big batch does not fit in memory
(**gradient accumulation**).

The run's step 1 does the same thing for one neuron: x = [0.8, −1.2, 2.0], w = [0.5, −0.3, 0.9],
b = −0.4. The weighted sum is 0.4 + 0.36 + 1.8 − 0.4 = 2.16, and σ(2.16) = 0.897. The sigmoid's
local derivative is z(1 − z) = 0.8966 × 0.1034 = 0.0927, and the weighted sum's derivative with
respect to w is x, so dz/dw = 0.0927 × [0.8, −1.2, 2.0] = [0.0742, −0.1113, 0.1854]. Autograd
printed exactly that.

Step 2 checks the whole network against 02.04's manual backprop: the largest difference is about
2×10⁻⁸ (1.9e-08 for `w2`). PyTorch computed in **float32** (32-bit floats, about 7 significant
digits) and the manual version in float64, so differences of that size are rounding, not bugs.

### Modules and losses

```python
nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 1))
```

- **`nn.Module`** is the base class for anything with parameters. Assigning a submodule or an
  `nn.Parameter` as an attribute registers it, so `model.parameters()` can find every weight
  without you listing them.
- **`nn.Linear(in, out)`** holds a weight of shape (out, in) and a bias of shape (out,), and
  computes `x @ W.T + b`. For `nn.Linear(30, 16)` that is a (16, 30) weight, transposed relative
  to 02.04's (30, 16). PyTorch initializes it randomly with a scheme similar in spirit to 02.04's.
- **`nn.Sequential`** chains modules in order, like a middleware stack. Its children are named
  by position, which is why the saved keys are `'0.weight'` and `'2.weight'` (position 1 is the
  ReLU, which has no parameters).

The model returns a raw score (a **logit**), and `nn.BCEWithLogitsLoss` applies the sigmoid
inside the loss. For more than two classes use `nn.CrossEntropyLoss` (logits in, softmax inside).

Why put the sigmoid inside the loss? In float32, σ(40) rounds to exactly 1.0. If the true label
is 0, the separate loss then needs ln(1 − 1.0) = ln(0), which is minus infinity (PyTorch's
`BCELoss` clamps the log at −100 to avoid a crash, which hides the real value). The fused
version uses an algebraically equal form, max(z, 0) − z·y + ln(1 + e^(−|z|)), which never takes
the log of 0. For z = 40 and y = 0 it gives 40 + ln(1 + e^(−40)) ≈ 40.0, the correct loss.

### Optimizers: what `step()` does

All optimizers read `.grad` and update the parameter in place. The symbols:

- **θ** ("theta"): one parameter value.
- **g**: its gradient at this step, ∂L/∂θ.
- **η** ("eta"): the learning rate.
- **t**: the step number, starting at 1.

The three rules you will meet most:

- **SGD** (stochastic gradient descent): θ ← θ − η·g. "Stochastic" refers to using a random
  mini-batch to estimate g.
- **SGD with momentum** (μ, "mu", typically 0.9): v ← μ·v + g, then θ ← θ − η·v. The **velocity**
  v is a running sum of past gradients, so consistent directions build speed and back-and-forth
  noise cancels out, like a heavy ball rolling downhill.
- **Adam**: keeps two running averages per parameter.
  - m ← β₁·m + (1 − β₁)·g: the average gradient (direction). β₁ ("beta one") defaults to 0.9.
  - v ← β₂·v + (1 − β₂)·g²: the average squared gradient (typical size). β₂ defaults to 0.999.
  - m̂ = m / (1 − β₁ᵗ) and v̂ = v / (1 − β₂ᵗ): **bias correction**. m and v start at 0, so
    early averages are too small; dividing by (1 − βᵗ) undoes that.
  - θ ← θ − η · m̂ / (√v̂ + ε), with ε ("epsilon") = 10⁻⁸ to avoid division by zero.

  Dividing by √v̂ normalizes each parameter's step by its own gradient size. A parameter with
  tiny gradients and one with huge gradients both move by roughly η per step. That is why Adam
  needs less learning-rate tuning.

#### Worked example: two steps of each optimizer

Minimize f(θ) = θ², whose gradient is g = 2θ, starting from θ = 1.0. Use η = 0.1 for all three
(main.py uses Adam with η = 0.01; 0.1 makes the numbers easier to follow).

| optimizer | step 1 | step 2 |
|---|---|---|
| SGD | g = 2.0, θ = 1.0 − 0.1 × 2.0 = 0.8 | g = 1.6, θ = 0.8 − 0.16 = 0.64 |
| momentum, μ = 0.9 | v = 2.0, θ = 1.0 − 0.1 × 2.0 = 0.8 | g = 1.6, v = 0.9 × 2.0 + 1.6 = 3.4, θ = 0.8 − 0.34 = 0.46 |

Adam, step by step:

| quantity | step 1 (θ = 1.0) | step 2 (θ = 0.9) |
|---|---|---|
| g = 2θ | 2.0 | 1.8 |
| m = 0.9·m + 0.1·g | 0 + 0.2 = 0.2 | 0.18 + 0.18 = 0.36 |
| v = 0.999·v + 0.001·g² | 0 + 0.004 = 0.004 | 0.003996 + 0.00324 = 0.007236 |
| m̂ = m / (1 − 0.9ᵗ) | 0.2 / 0.1 = 2.0 | 0.36 / 0.19 = 1.8947 |
| v̂ = v / (1 − 0.999ᵗ) | 0.004 / 0.001 = 4.0 | 0.007236 / 0.001999 = 3.6198 |
| √v̂ | 2.0 | 1.9026 |
| step = 0.1 × m̂ / √v̂ | 0.1 × 2.0 / 2.0 = 0.1 | 0.1 × 1.8947 / 1.9026 = 0.0996 |
| new θ | 0.9 | 0.8004 |

What to read from the tables:

- SGD's step shrinks as the gradient shrinks (0.2, then 0.16).
- Momentum's second step (0.34) is bigger than its first, because the velocity remembered the
  first gradient. On a long slope that speeds things up; near a minimum it can overshoot.
- Adam's step is about η = 0.1 both times, regardless of the gradient's size. Bias correction is
  what makes step 1 sensible: without it, m = 0.2 and √v = 0.063 would give a step of 0.316. If
  the gradient were 1,000 times smaller (g = 0.002), Adam's first step would still be 0.1, while
  SGD's would be 0.0002.

### Mini-batches and gradient noise

The true gradient is the average of the per-example gradients over the whole training set. A
**mini-batch** gradient averages over a random subset instead. Suppose four examples have
per-example gradients 1, 3, −1, and 5 for some weight. The full-batch gradient is
(1 + 3 − 1 + 5) / 4 = 2. With batches of two:

- batch {1, 3} gives 2, batch {−1, 5} gives 2 (lucky);
- batch {1, −1} gives 0, batch {3, 5} gives 4 (unlucky).

Each mini-batch gradient is correct on average but noisy. The noise shrinks as batches grow:
its standard deviation falls roughly with 1/√B, where B is the batch size, so four times the
batch halves the noise. Some noise is even useful, because it can shake the parameters out of
poor flat regions.

In this lesson, 455 training examples with `batch_size=32` give 14 full batches and one batch of
7: the run's "15 batches each". That is 15 updates per epoch instead of 02.04's one. An
**epoch** is one full pass over the training data. `shuffle=True` reshuffles every epoch so
batches differ each time. Note the loss is averaged per batch, so the loop multiplies by
`len(yb)` to weight the short last batch correctly.

### The training loop

```mermaid
flowchart LR
    D[DataLoader: shuffled batches of 32] --> Z[optimizer.zero_grad]
    Z --> F[forward: logits = model x]
    F --> L[loss = loss_fn logits, y]
    L --> B[loss.backward: autograd fills .grad]
    B --> S[optimizer.step: update parameters]
    S --> D
```

*What to notice:* `zero_grad()` is needed because PyTorch **adds** new gradients to `.grad` by
default. Forget it and every step uses the sum of all past gradients.

```mermaid
sequenceDiagram
    participant Loop as training loop
    participant M as model
    participant G as autograd graph
    participant O as Adam
    Loop->>O: zero_grad()
    Loop->>M: model(xb)
    M->>G: record Linear, ReLU, Linear
    Loop->>G: loss.backward()
    G->>M: fill .grad on all 4 parameter tensors
    G->>G: free the graph
    Loop->>O: step()
    O->>M: update weights using .grad, m, v
```

*What to notice:* the graph lives for one iteration only; the optimizer's m and v live for the
whole training run.

- **Adam** here reached 0.974 test accuracy by epoch 10 and 0.982 by epoch 30.
- **`model.train()` / `model.eval()`** switch layers such as dropout and batch normalization between training and inference behavior. **Dropout** randomly zeroes a fraction of activations during training so the network cannot rely on any single unit; at inference it is switched off.
- **`torch.no_grad()`** skips gradient bookkeeping during inference, which saves memory and time.

### Saving

`model.state_dict()` is an ordered dict of parameter tensors (`'0.weight'`, `'0.bias'`, ...).
Save it with `torch.save` and load it into a freshly constructed model with `load_state_dict`.
This is exactly how pretrained LLM weights are distributed and loaded (03.06). The state dict
holds only numbers; the architecture comes from your code, so the model you load into must have
the same layer shapes. That split is like a database dump and its schema: the dump is useless
without a matching schema.

### Why it is designed this way

- **Define-by-run graphs.** PyTorch records the graph while ordinary Python runs, rather than
  asking you to declare the graph first. You can debug with `print` and breakpoints and use normal
  control flow. The cost is some overhead per operation, which `torch.compile` reduces.
- **Reverse-mode differentiation.** One backward pass gives the gradient of one scalar loss with
  respect to every parameter. Forward-mode differentiation would need one pass per parameter,
  which is what makes numerical gradients (02.04) hopeless at scale.
- **Accumulating `.grad`.** Adding instead of overwriting supports shared weights (a tensor used
  twice, as `a` was above) and gradient accumulation across batches. The price is that you must
  clear it.
- **Logits plus a fused loss.** Keeping the final activation inside the loss gives numerically
  stable formulas that a separate sigmoid and log cannot.
- **Adam as the default.** Per-parameter step sizes make it forgiving across layers whose
  gradients differ by orders of magnitude. Well-tuned SGD with momentum can match or beat it on
  some tasks, but it takes more tuning.

### Variants and related ideas

- **AdamW**: Adam with weight decay (the L2 idea from 02.03) applied directly to the weights. The
  usual choice for Transformers and fine-tuning in Module 13.
- **Learning-rate schedules** (`torch.optim.lr_scheduler`): warm up, then decay η over training.
- **Gradient clipping** (`torch.nn.utils.clip_grad_norm_`): caps the gradient's size to prevent
  exploding updates.
- **Mixed precision**: computing in 16-bit floats on GPUs for speed and memory, with safeguards.
- **`torch.compile`**: turns the recorded Python operations into optimized kernels.
- **Higher-level trainers** (Hugging Face `Trainer`): wrap exactly this loop.

### Failure modes and limits

- **Accumulated gradients.** Forgetting `zero_grad()` makes updates grow every step; the loss
  usually becomes erratic or explodes. Experiment 1 lets you watch it happen.
- **Graphs kept alive.** Storing `loss` instead of `loss.item()` in a list keeps every step's
  graph in memory. Memory use climbs steadily until the process runs out.
- **In-place edits of tensors autograd still needs.** Modifying a tensor in place after it was
  used raises "one of the variables needed for gradient computation has been modified by an
  inplace operation". Use out-of-place operations in the forward pass.
- **Wrong mode.** Evaluating in train mode leaves dropout on and gives random, lower scores.
- **Learning rate too high for Adam.** Adam's steps are about η in size, so η = 0.5 (fine for
  02.04's SGD) would make Adam bounce around. Typical Adam values are 10⁻⁴ to 10⁻².
- **Silent dtype mismatches.** NumPy defaults to float64 and PyTorch to float32. Mixing them
  raises errors or wastes memory; convert once at the boundary, as `load_tensors()` does.
- **Tiny models do not need a GPU.** This 513-parameter network trains in 0.11 s on a CPU. Moving
  each small batch to a GPU can cost more than the computation saves.

### Check your understanding

1. In the tiny expression above, why is a.grad 16 rather than 24 or −8?

   <details><summary>Answer</summary>

   `a` is used twice: once in c = a × b and once in d = c + a. Its gradient is the sum of both
   paths: 24 through the multiplication and −8 through the addition, so 16.

   </details>

2. You call `loss.backward()` twice on two batches without `zero_grad()` in between, then
   `optimizer.step()`. What gradient does the optimizer use?

   <details><summary>Answer</summary>

   The sum of the two batches' gradients. That is deliberate gradient accumulation if you meant it
   (often with the loss divided by the number of batches), and a bug if you did not.

   </details>

3. A parameter's gradient is 0.002 on every step. With η = 0.01, roughly how far do SGD and Adam
   move it per step?

   <details><summary>Answer</summary>

   SGD moves it 0.01 × 0.002 = 0.00002. Adam moves it about η = 0.01, because m̂ / √v̂ is close to
   1 when the gradient is constant. Adam's step size does not depend on the gradient's scale.

   </details>

4. Why does the model output logits and use `BCEWithLogitsLoss`, instead of ending with
   `nn.Sigmoid()` and using `BCELoss`?

   <details><summary>Answer</summary>

   For large logits, float32 rounds the sigmoid to exactly 0 or 1, and the separate loss then takes
   the log of 0. The fused loss uses an equivalent formula that never does, so it stays accurate
   and its gradients stay finite.

   </details>

5. Going from `batch_size=32` to `batch_size=128`, what happens to the number of updates per epoch
   and to the noise in each gradient estimate?

   <details><summary>Answer</summary>

   Updates per epoch drop from 15 to 4 (455 / 128, rounded up). The gradient noise roughly halves,
   because its standard deviation scales with 1/√B and √(128/32) = 2.

   </details>

## Code Walkthrough

- `load_tensors()` standardizes with training statistics, as before, and converts to `float32`, the default dtype for neural networks.
- `manual_gradients()` is 02.04's backprop condensed, so the comparison in step 2 is self-contained.
- Step 3 calls `optimizer.zero_grad()` → forward → `loss.backward()` → `optimizer.step()` for every batch, and accumulates `loss.item() * len(yb)` to get the mean loss per example.
- `accuracy()` puts the model in eval mode and wraps inference in `torch.no_grad()`.

## Run It

```bash
uv run python modules/02-ai-foundations/05-pytorch-network/main.py
```

Output (captured in CI on CPU):

```text
  torch version                2.15.0+cpu
  device                       cpu

[Step 1] Tensors and autograd
------------------------------------------------------------------------
  sigmoid(x . w + b)           0.897
  dz/dw from autograd          [0.0742, -0.1113, 0.1854]
  check: z(1-z) * x            [0.0742, -0.1113, 0.1854]

[Step 2] Autograd vs. our hand-written backprop from 02.04
------------------------------------------------------------------------
  parameter  shape     max |autograd - manual|
  ---------  --------  -----------------------
  w1         (30, 16)  9.4e-09
  b1         (16,)     1.2e-09
  w2         (16, 1)   1.9e-08
  b2         (1,)      3.1e-09

[Step 3] Train with mini-batches and Adam
------------------------------------------------------------------------
  epoch  train loss  test accuracy
  -----  ----------  -------------
  1      0.4320      0.921
  5      0.0521      0.956
  10     0.0358      0.974
  20     0.0163      0.974
  30     0.0074      0.982
  training time                0.11 s for 30 epochs (15 batches each)

[Step 4] Save and reload the trained weights
------------------------------------------------------------------------
  state_dict keys              ['0.weight', '0.bias', '2.weight', '2.bias']
  reloaded accuracy            0.982
  trainable parameters         513
```

## Experiment

1. Delete `optimizer.zero_grad()` and rerun. What happens to the loss?
2. Replace Adam with `torch.optim.SGD(model.parameters(), lr=0.5)`. How many epochs does it need to match Adam?
3. Change `batch_size` to 1 and to 455. Compare speed and how smooth the loss curve is.
4. Add `nn.Dropout(0.3)` after the ReLU. Does the test accuracy at epoch 30 change? Try `accuracy()` without `model.eval()`.
5. If you have a GPU or Apple Silicon, compare timings. For a network this small, why might the CPU win?

## Exercises

Open `exercises.py`.

1. **Easy:** `count_parameters(model, trainable_only)`. Module 13 uses this to show that LoRA trains under 1% of a model's weights.
2. **Medium:** `TicketMLP`: a custom `nn.Module` with dropout and a 3-class output.
3. **Hard:** `train_one_epoch(model, loader, optimizer, loss_fn)`: the standard loop, returning loss correctly weighted by batch size.

```bash
uv run pytest modules/02-ai-foundations/05-pytorch-network --target=exercises
```

## Common Pitfalls

- **Forgetting `zero_grad()`.** Gradients accumulate across steps.
- **Sigmoid plus `BCELoss` instead of `BCEWithLogitsLoss`.** Less stable. Softmax plus `NLLLoss` instead of `CrossEntropyLoss` has the same problem.
- **Evaluating in train mode.** Dropout stays on and results are random. Call `model.eval()`.
- **Device mismatches.** "Expected all tensors to be on the same device": move both the model and every batch with `.to(device)`.
- **`loss` instead of `loss.item()` when logging.** Keeping the tensor keeps its whole computation graph alive, and memory grows every step.
- **Reusing 02.04's learning rate with Adam.** Adam's step is roughly η per parameter, so η = 0.5 is far too large. Start around 10⁻³ to 10⁻².
- **Feeding float64 NumPy arrays straight in.** `nn.Linear` weights are float32; convert inputs with `dtype=torch.float32` at the boundary.

## Industry Reality Check

- **Established:** PyTorch is the default for deep learning research and open models. The training loop here is universal.
- **Emerging:** compilation (`torch.compile`) and higher-level training libraries that hide the loop (Hugging Face `Trainer`, used in Module 13). Useful, but you'll debug them with this lesson's mental model.
- **Likely hype:** "you need a GPU to do deep learning." To *learn* it, and for small models like this one, a CPU is fine. GPUs matter for large models and large data.

## Key Takeaways

- Autograd records the forward pass and computes every gradient with `backward()`. It matched our hand-derived gradients to 10⁻⁸.
- Models are `nn.Module`s. Use logits with `BCEWithLogitsLoss` or `CrossEntropyLoss`.
- The loop is `zero_grad` → forward → loss → `backward` → `step`, over mini-batches from a DataLoader.
- Use `model.eval()` and `torch.no_grad()` for inference.
- `state_dict` is how weights are saved, shared, and loaded.

## Go Deeper

- 🛠 **Learn the Basics**, PyTorch Tutorials (Beginner). Tensors, datasets, models, autograd, optimization, and saving, in that order. [pytorch.org](https://pytorch.org/tutorials/beginner/basics/intro.html)
- 🛠 **A Gentle Introduction to torch.autograd**, PyTorch Tutorials (Intermediate). How the computation graph is built and traversed. [pytorch.org](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)
- 🎥 **Neural Networks: Zero to Hero, lecture 2: makemore part 1**, Andrej Karpathy (Intermediate). Moves from hand-written gradients to PyTorch on a real language task. [youtube.com](https://www.youtube.com/watch?v=PaCmpygFfXo)

## Next

[02.06 — Overfitting, Splits, and Evaluation Metrics](../06-overfitting-and-evaluation/README.md)
