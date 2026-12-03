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

**Version note:** this course installs the CPU-only PyTorch build on Linux and Windows (about
200 MB instead of several GB). Code is identical on GPU; `pick_device()` uses CUDA or Apple MPS
automatically when available. See `docs/troubleshooting.md` for GPU installs.

## The Big Idea (Plain English)

In 02.04 you worked out by hand, for every dial on the machine, which way to turn it. PyTorch
watches you build the machine and works out the directions itself. You describe *what* the
machine computes, and the framework handles *how to improve it*.

## Where You've Seen This

PyTorch is the dominant framework for research and for most open-weight LLMs; Hugging Face
`transformers` (03.06) is built on it, and so is the LoRA fine-tuning in Module 13. Every
production training script follows the loop in step 3: the 513-parameter tumor classifier here
and a 70-billion-parameter LLM have the same skeleton.

## How It Actually Works

### Autograd

```python
w = torch.tensor([0.5, -0.3, 0.9], requires_grad=True)
z = torch.sigmoid(x @ w - 0.4)
z.backward()  # fills w.grad with dz/dw
```

Step 1 checks the result against the formula σ(z)(1 − σ(z))·x. Step 2 checks the whole network
against 02.04's manual backprop: the largest difference is about 2×10⁻⁸, which is float32
rounding.

### Modules and losses

```python
nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 1))
```

`nn.Linear(30, 16)` stores its weight as (16, 30), transposed relative to 02.04; PyTorch
computes `x @ W.T + b`. The model returns a raw score (a **logit**), and
`nn.BCEWithLogitsLoss` applies the sigmoid inside the loss, which is numerically stable for
large logits. For more than two classes use `nn.CrossEntropyLoss` (logits in, softmax inside).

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

- **Mini-batches.** Instead of all 455 examples per step (02.04), use batches of 32: 15 updates per epoch, noisier but much faster. It's also the only option when data doesn't fit in memory.
- **Adam** adapts the step size per parameter, so it needs less learning-rate tuning than plain gradient descent. Here it reached 97.4% test accuracy in 10 epochs.
- **`model.train()` / `model.eval()`** switch layers such as dropout and batch normalization between training and inference behavior.
- **`torch.no_grad()`** skips gradient bookkeeping during inference, which saves memory and time.

### Saving

`model.state_dict()` is an ordered dict of parameter tensors (`'0.weight'`, `'0.bias'`, ...).
Save it with `torch.save` and load it into a freshly constructed model with `load_state_dict`.
This is exactly how pretrained LLM weights are distributed and loaded (03.06).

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
