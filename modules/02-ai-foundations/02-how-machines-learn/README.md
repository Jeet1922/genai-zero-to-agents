# 02.02 — How Machines Learn
> Prerequisites: [02.01](../01-ai-ml-dl-genai/README.md) | Time: 1 h | Requires: local
> Library versions: numpy 2.5.5

## Learning Objectives

You will be able to:

1. Name the parts of a learning problem: features, labels, model, parameters, loss.
2. Explain gradient descent and derive the gradient of mean squared error.
3. Implement training from scratch with NumPy and read a loss curve.
4. Predict how the learning rate affects training, including divergence.
5. Separate training (expensive, once) from inference (cheap, per request).

## Connecting to What You Know

Training is an optimization loop, like a load-testing script tuning a config value until
latency stops improving, except with thousands of knobs, and the "latency" is a loss function
you define. Each iteration runs the model on the data (forward pass), measures how wrong it is
(loss), computes which direction makes it less wrong for **every** knob at once (the gradient),
and nudges every knob a little that way.

## The Big Idea (Plain English)

You're blindfolded on a hillside and want to reach the valley floor. You can't see the map, but
you can feel the slope under your feet. Take a small step downhill, feel again, step again.
Steps too small and it takes forever. Steps too big and you leap over the valley and up the
other side, further from the bottom each time.

## Where You've Seen This

Every model in this course is trained this way: the shipping-cost line here, the neural network
in 02.04, and the large language models behind Module 04, trained with the same downhill-step
idea on trillions of tokens. Pricing engines, demand forecasts, and delivery-time estimates at
retailers and logistics companies are often small regressions like this one.

## How It Actually Works

### The pieces

| Term | Here | General meaning |
|---|---|---|
| example | one shipment | one row of data |
| features *x* | weight (kg), distance (100 km) | inputs |
| label *y* | cost (USD) | the known answer |
| model | ŷ = w₁·weight + w₂·distance + b | a function with adjustable parts |
| parameters | w₁, w₂, b | the adjustable parts that training finds |
| loss | mean squared error | one number for "how wrong" |

### The loss: mean squared error

MSE = (1/n) Σ (ŷᵢ − yᵢ)²

Square each error so over- and under-predictions both count and large errors count much more,
then average. A perfect model has MSE 0. Here the data contains random noise with variance
2.25, so the best achievable MSE is about 2.25. The trained model reaches 2.20, meaning it has
learned everything learnable.

### The gradient

The gradient tells you, for each parameter, how much the loss changes if you nudge that
parameter. For MSE with a linear model, calculus gives:

∂MSE/∂w = (2/n) · Σ (ŷᵢ − yᵢ) · xᵢ    and    ∂MSE/∂b = (2/n) · Σ (ŷᵢ − yᵢ)

In words: each example's error, times the input that caused it, averaged. In NumPy that is
`2 / n * x.T @ error`, one line for all weights.

### The update

w ← w − η · ∂MSE/∂w

η (eta) is the **learning rate**. Subtracting the gradient moves downhill.

```mermaid
flowchart LR
    A[parameters w, b] --> F[forward: predictions = x @ w + b]
    F --> L[loss = mean of squared errors]
    L --> G[gradient: how loss changes per parameter]
    G --> U[update: w -= lr * gradient]
    U --> A
```

*What to notice:* this four-step loop is all of "training". Frameworks automate the gradient
step (02.05) but not the idea.

### Learning rate

| learning rate | loss after 300 epochs | what happened |
|---|---|---|
| 0.0002 | 4.39 | too cautious: still descending |
| 0.002 | 3.89 | good |
| 0.009 | diverged | each step overshoots further, and the loss explodes to infinity |

Why 0.009 explodes: the loss surface is steepest along the distance feature (values up to
30), and a step larger than about 2 / (steepness) overshoots. Scaling features to similar
ranges (02.03) lets one learning rate work for all of them.

### A missing feature biases the model

With weight alone, the model can't see distance, so it folds distance's average effect
(about 0.9 × 15 ≈ 14) into the bias: b = 19.6 instead of the true 4.5. The loss stays at 61.9
however long you train. Missing features cause errors that more training can't fix.

## Code Walkthrough

- `make_shipments()` generates data from a known formula plus noise, so we can check whether training recovers the truth: it finds 1.80, 0.91, and 4.40 against true 1.8, 0.9, and 4.5.
- `train()` is batch gradient descent: every epoch uses all 200 examples. It records the loss every `log_every` epochs and stops if the loss becomes infinite.
- `np.column_stack` builds the (200, 2) feature matrix. `x @ w + b` computes all predictions at once (01.10).
- `np.errstate(over="ignore")` silences the overflow warning in the deliberate divergence demo.

## Run It

```bash
uv run python modules/02-ai-foundations/02-how-machines-learn/main.py
```

Output (captured in CI; trimmed):

```text
[Step 2] A model with one feature: cost = w * weight + b
------------------------------------------------------------------------
  epoch  loss (MSE)
  -----  ----------
  0      1,646.78
  2000   64.11
  4000   61.98
  6000   61.92
  8000   61.92
  10000  61.92
  learned w (per kg)           1.732   (true value 1.8)
  learned b (base)             19.594
  why b is off                 distance is missing, so the model hides its effect in b

[Step 3] Add a second feature: cost = w1 * weight + w2 * distance + b
------------------------------------------------------------------------
  epoch  loss (MSE)
  -----  ----------
  0      1,646.78
  5000   2.22
  10000  2.20
  15000  2.20
  20000  2.20
  learned w1, w2, b            1.80, 0.91, 4.40
  true values                  1.8, 0.9, 4.5
  final loss vs. noise         2.20 vs. noise variance 2.25

[Step 4] The learning rate decides whether training works
------------------------------------------------------------------------
  learning rate  loss after 300 epochs
  -------------  ---------------------
  0.0002         4.39
  0.002          3.89
  0.009          diverged (inf/nan)

[Step 5] Training vs. inference
------------------------------------------------------------------------
  Training: 20,000 passes over the data to find w and b (done once).
  Inference: one multiply-add per prediction (done per request).
  quote for 7.5 kg, 1,200 km   $28.82
```

## Experiment

1. Standardize both features (`(x - x.mean(0)) / x.std(0)`) and find the largest learning rate that still converges. How many epochs do you need now?
2. Increase the noise from 1.5 to 5. What is the lowest loss you can reach, and why?
3. Replace MSE with mean absolute error in `train` (its gradient is `sign(error) · x`). How do the learned parameters change if you add a few extreme outliers to `y`?
4. Use only 10 examples instead of 200. How close do the parameters get to the truth?

## Exercises

Open `exercises.py`.

1. **Easy:** `mae(pred, y)`.
2. **Medium:** `mse_gradients(w, b, x, y)`: the test checks your formula against finite differences, the same gradient check used in 02.04.
3. **Hard:** `fit_line(x, y, lr, epochs, tol)`: gradient descent with early stopping and divergence detection.

```bash
uv run pytest modules/02-ai-foundations/02-how-machines-learn --target=exercises
```

## Common Pitfalls

- **Unscaled features.** One large-valued feature forces a tiny learning rate for all of them. Standardize first.
- **Reading a flat loss as "done" without a baseline.** Compare with the noise level or a trivial model.
- **Confusing epochs with progress.** Step 2's loss stops at 61.9 forever. The model is wrong because a feature is missing, not because training is short.
- **Treating early stopping on a rising loss as convergence.** A loss that goes *up* means divergence, not success. CI caught exactly this bug in the reference solution while this lesson was written.

## Industry Reality Check

- **Established:** gradient descent and its variants (SGD, Adam) train practically every modern model, from linear regression to LLMs.
- **Emerging:** learning-rate schedules and optimizers tuned for huge models (warmup, cosine decay). The same idea at vastly larger scale.
- **Likely hype:** "the model figures out what matters by itself." It only sees the features you give it. Leave one out and no amount of training recovers it, as step 2 shows.

## Key Takeaways

- A learning problem is features, labels, a parameterized model, and a loss to minimize.
- Gradient descent repeats forward pass → loss → gradient → small step downhill.
- The MSE gradient is "error times input, averaged", one line of NumPy.
- Too high a learning rate diverges and too low crawls. Scaling features helps.
- Training is expensive and done once; inference is cheap and done per request.

## Go Deeper

- 🎥 **Gradient descent, how neural networks learn**, 3Blue1Brown (Beginner). The visual intuition behind the downhill walk. [youtube.com](https://www.youtube.com/watch?v=IHZwWFHWa-w)
- 📄 **An overview of gradient descent optimization algorithms**, Sebastian Ruder (Intermediate). From plain gradient descent to momentum and Adam, clearly compared. [arxiv.org](https://arxiv.org/abs/1609.04747)
- 🛠 **Machine Learning Crash Course: Linear regression**, Google for Developers (Beginner). Interactive exercises on loss, gradient descent, and learning rate. [developers.google.com](https://developers.google.com/machine-learning/crash-course/linear-regression)

## Next

[02.03 — Your First Model with scikit-learn](../03-first-model-scikit-learn/README.md)
