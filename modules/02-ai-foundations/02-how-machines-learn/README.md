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

Two other things you know behave the same way. A retry loop with exponential backoff adjusts
one number (the delay) based on feedback; gradient descent adjusts many numbers based on
feedback, every iteration. And a control loop such as an autoscaler compares a measured value
with a target and moves the setting in proportion to the gap. The gradient is that "move in
proportion to the gap" rule, worked out exactly for every parameter by calculus.

## The Big Idea (Plain English)

You're blindfolded on a hillside and want to reach the valley floor. You can't see the map, but
you can feel the slope under your feet. Take a small step downhill, feel again, step again.
Steps too small and it takes forever. Steps too big and you leap over the valley and up the
other side, further from the bottom each time.

Map each part of the hike onto training. Your position on the hillside is the current set of
parameters (two coordinates if there are two knobs). Your height at that position is the loss:
how wrong the model is with those parameters. The valley floor is the set of parameters with
the lowest loss. Feeling the slope under your feet is computing the gradient: it tells you which
way is downhill and how steep it is, without seeing anything else of the landscape. The length
of your stride is the learning rate. A long narrow valley is the tricky case: the walls are
steep side to side but the floor slopes gently along its length. A stride that is safe along
the floor sends you bouncing from wall to wall. That is what unscaled features do to training.

The analogy breaks down in two ways. Real models have millions or billions of parameters, so
the "hillside" has that many directions, and nobody can picture it; the arithmetic is the same,
but intuition from two dimensions only goes so far. And for the linear model in this lesson,
the landscape is a single smooth bowl with one lowest point, so walking downhill always gets
you there. Neural networks (02.04) have bumpier landscapes, where downhill leads to *a* low
point, not necessarily the lowest one.

## Where You've Seen This

Every model in this course is trained this way: the shipping-cost line here, the neural network
in 02.04, and the large language models behind Module 04, trained with the same downhill-step
idea on trillions of tokens. Pricing engines, demand forecasts, and delivery-time estimates at
retailers and logistics companies are often small regressions like this one.

## How It Actually Works

### The problem

A logistics team wants an instant shipping quote: given a package's weight and the distance,
predict the cost. They have 200 past shipments with known costs. Nobody knows the exact pricing
formula; it was set by contracts and has random variation. You could guess the formula by hand,
"maybe $1.50 per kg plus $1 per 100 km plus $5", check it against the data, and fiddle. With two
inputs that is tedious. With 50 inputs it is hopeless, and for a language model with billions of
parameters it is absurd. You need a procedure that turns "how wrong am I?" into "change each
number by this much" automatically. That procedure is **gradient descent**.

### Intuition, built step by step

**Step 1: the pieces of a learning problem.**

| Term | Here | General meaning |
|---|---|---|
| example | one shipment | one row of data |
| features *x* | weight (kg), distance (100 km) | inputs |
| label *y* | cost (USD) | the known answer |
| model | ŷ = w₁·weight + w₂·distance + b | a function with adjustable parts |
| parameters | w₁, w₂, b | the adjustable parts that training finds |
| loss | mean squared error | one number for "how wrong" |

ŷ (read "y-hat") is the model's prediction; y is the true answer. Each **weight** wᵢ is how much
the prediction changes per unit of its feature, for example dollars per kg. The **bias** b is the
prediction when every feature is 0, here the base fee. This model is called **linear
regression**: "linear" because the prediction is a weighted sum, "regression" because it
predicts a number.

**Step 2: one number for how wrong.** To improve the model you need a single score to minimize.
That score is the **loss**. Different losses encode different ideas of "wrong"; this lesson uses
mean squared error, defined below.

**Step 3: the loss depends on the parameters.** The data is fixed during training. So the loss
is a function of the parameters alone: change w or b, and the loss changes. Picture loss as the
height of a landscape over all possible parameter values. That landscape is the **loss
surface**.

**Step 4: the slope tells you which way to go.** At any point on the surface, you can ask: if I
increase w a tiny bit, does the loss go up or down, and how fast? That rate is the derivative,
explained next. Move each parameter against its slope, and the loss goes down.

**Step 5: repeat.** One small step rarely reaches the bottom. Recompute the slopes at the new
position and step again. Each full pass over the training data is an **epoch**.

### A calculus refresher, from zero

**Slope.** For a straight line, slope is "rise over run": how much the output changes per unit
of input. The line y = 3x + 1 has slope 3 everywhere.

**Derivative.** A curve has a different slope at each point. The **derivative** of a function
f at a point is the slope of the curve right at that point: the change in f divided by a tiny
change in its input, as that change shrinks towards zero. It is written df/dw ("the derivative
of f with respect to w").

Check it with numbers. For f(w) = w², at w = 3: f(3.001) = 9.006001 and f(2.999) = 8.994001. The
change in f is 0.012 over a change in w of 0.002, a slope of 6. The rule for this function is
d(w²)/dw = 2w, and 2 × 3 = 6. Three facts are all this lesson needs:

1. d(w²)/dw = 2w. Squaring something has slope "twice the thing".
2. d(c·w)/dw = c for a constant c. A line's slope is its multiplier.
3. d(c)/dw = 0 for a constant c. Something that doesn't depend on w doesn't change with w.

**Sign of the derivative.** Positive: increasing w increases f, so to decrease f you decrease w.
Negative: increasing w decreases f, so you increase w. Zero: you're at a flat spot, such as the
bottom of a bowl. In every case, "move w by minus the derivative" goes downhill.

**Chain rule.** When a function is built from steps, say f depends on e, and e depends on w, the
slopes multiply: df/dw = (df/de) · (de/dw). In words: if f changes 4 units per unit of e, and e
changes 2 units per unit of w, then f changes 8 units per unit of w. This is the only rule
needed to differentiate a loss through a model, and it is what frameworks automate as
**backpropagation** (02.04, 02.05).

**Partial derivative.** When f depends on several inputs, such as w and b, the **partial
derivative** ∂f/∂w (the curly ∂ marks "partial") is the slope with respect to w while holding
every other input fixed. The **gradient** is the list of all partial derivatives, one per
parameter. It points in the direction of steepest increase, so its negative points steepest
downhill.

### Precise definition

#### The loss: mean squared error

MSE = (1/n) Σ (ŷᵢ − yᵢ)²

- n is the number of examples (200 in `main.py`).
- i runs over the examples, from 1 to n. ŷᵢ is the prediction and yᵢ the label for example i.
- (ŷᵢ − yᵢ) is the **error** (or residual) for example i, in dollars. Squaring gives dollars
  squared.
- Σ adds up the squared errors, and (1/n) turns the sum into an average.

Square each error so over- and under-predictions both count and large errors count much more,
then average. A perfect model has MSE 0. Here the data contains random noise with variance
2.25, so the best achievable MSE is about 2.25. The trained model reaches 2.20, meaning it has
learned everything learnable.

The noise in `make_shipments()` has a standard deviation of 1.5 dollars, and variance is the
square of that, 1.5² = 2.25. No model can predict random noise, so about 2.25 is the floor. The
trained model's 2.20 is slightly below it because this particular sample of 200 noise values
happens to be a bit smaller than average.

#### The gradient, derived

Take one feature first, so the model is ŷᵢ = w·xᵢ + b, and write eᵢ = ŷᵢ − yᵢ = w·xᵢ + b − yᵢ.

1. The loss for one example is eᵢ². By fact 1, its derivative with respect to eᵢ is 2eᵢ.
2. How does eᵢ change with w, holding b fixed? In w·xᵢ + b − yᵢ, the term w·xᵢ has slope xᵢ
   (fact 2), and b and yᵢ are constants (fact 3). So ∂eᵢ/∂w = xᵢ.
3. How does eᵢ change with b, holding w fixed? b has slope 1, the rest are constants. So
   ∂eᵢ/∂b = 1.
4. Chain rule: ∂(eᵢ²)/∂w = 2eᵢ · xᵢ, and ∂(eᵢ²)/∂b = 2eᵢ · 1 = 2eᵢ.
5. The derivative of an average is the average of the derivatives, so:

∂MSE/∂w = (2/n) · Σ (ŷᵢ − yᵢ) · xᵢ    and    ∂MSE/∂b = (2/n) · Σ (ŷᵢ − yᵢ)

In words: each example's error, times the input that caused it, averaged. In NumPy that is
`2 / n * x.T @ error`, one line for all weights.

Read the formula as a blame assignment. An example with a big error and a big input value
gets a big say in how w changes. An example whose error is 0 contributes nothing. If most
predictions are too high (positive errors) on examples with positive x, the gradient for w is
positive and the update lowers w. With several features, each weight wⱼ gets the same formula
with its own feature xᵢⱼ, which is what the matrix product `x.T @ error` computes: x has shape
(n, d), error has shape (n,), and the result has shape (d,), one partial derivative per weight.

#### The update

w ← w − η · ∂MSE/∂w

η (eta) is the **learning rate**. Subtracting the gradient moves downhill.

The arrow means "replace w with". The same update applies to b, and to every weight. η is a
**hyperparameter**: a setting you choose before training, as opposed to a parameter that
training learns.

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

### Worked example by hand: three steps of gradient descent

Three data points generated by y = 2x + 1 with no noise, so the right answer is w = 2, b = 1:

| i | xᵢ | yᵢ |
|---|---|---|
| 1 | 1 | 3 |
| 2 | 2 | 5 |
| 3 | 3 | 7 |

Start at w = 0, b = 0, with learning rate η = 0.1 and n = 3. Values are rounded to 4 decimal
places for display; the arithmetic was done at full precision.

**Step 1.**

- Predictions ŷ = 0·x + 0 = [0, 0, 0]. Errors e = ŷ − y = [−3, −5, −7].
- Loss: (9 + 25 + 49) / 3 = 83 / 3 = 27.6667.
- ∂MSE/∂w = (2/3) · (−3·1 + −5·2 + −7·3) = (2/3) · (−34) = −22.6667.
- ∂MSE/∂b = (2/3) · (−3 − 5 − 7) = (2/3) · (−15) = −10.
- Update: w = 0 − 0.1 · (−22.6667) = 2.2667. b = 0 − 0.1 · (−10) = 1.0.

Both gradients are negative (every prediction is too low), so both parameters increase. w has
overshot: it is now 2.2667, above the true 2.

**Step 2.**

- Predictions: 2.2667·x + 1 = [3.2667, 5.5333, 7.8]. Errors: [0.2667, 0.5333, 0.8].
- Loss: (0.0711 + 0.2844 + 0.64) / 3 = 0.3319.
- ∂MSE/∂w = (2/3) · (0.2667·1 + 0.5333·2 + 0.8·3) = (2/3) · 3.7333 = 2.4889.
- ∂MSE/∂b = (2/3) · (0.2667 + 0.5333 + 0.8) = (2/3) · 1.6 = 1.0667.
- Update: w = 2.2667 − 0.24889 = 2.0178. b = 1.0 − 0.10667 = 0.8933.

Now every prediction is too high, the gradients are positive, and both parameters decrease.

**Step 3.**

- Predictions: 2.0178·x + 0.8933 = [2.9111, 4.9289, 6.9467]. Errors: [−0.0889, −0.0711, −0.0533].
- Loss: 0.0053.
- ∂MSE/∂w = −0.2607. ∂MSE/∂b = −0.1422.
- Update: w = 2.0178 + 0.02607 = 2.0439. b = 0.8933 + 0.01422 = 0.9076.

| After step | w | b | Loss before the step |
|---|---|---|---|
| 0 (start) | 0 | 0 | 27.6667 |
| 1 | 2.2667 | 1.0 | 0.3319 (at step 2) |
| 2 | 2.0178 | 0.8933 | 0.0053 (at step 3) |
| 3 | 2.0439 | 0.9076 | 0.0013 (at step 4) |

The loss fell from 27.67 to 0.0013 in three updates. After that, progress slows: w is close to 2,
but b is still 0.09 below 1. Continuing at η = 0.1 for 200 steps reaches w ≈ 2.0003 and
b ≈ 0.9992. You can confirm the gradient formula itself numerically, the way Exercise 2's test
does: nudging w by ±0.000001 at the start point changes the loss by an amount whose slope is
−22.6667, matching step 1.

### Loss surfaces, learning rate, and convergence

For a linear model with MSE, the loss surface is a bowl (mathematically, **convex**): it curves
upwards in every direction and has exactly one lowest point. Gradient descent on a convex
surface with a small enough learning rate always reaches that point.

**How small is small enough?** The steepness of the bowl's walls is measured by its
**curvature**: how quickly the slope changes as you move. Along a direction with curvature c,
a step of learning rate η moves you η · c times your current distance from the bottom. If
η · c is below 1, you stop short of the bottom. Between 1 and 2, you overshoot but land closer
than you started, so you zigzag inwards. Above 2, you land further up the opposite wall than
where you started, and every step makes it worse. That is **divergence**. For a bowl whose
steepest curvature is c, the threshold is a learning rate of 2 / c.

For the three-point example, the steepest curvature works out to about 11.09, so the threshold
is about 2 / 11.09 ≈ 0.18. Running the same code confirms it: η = 0.17 converges, and η = 0.19
blows up to a loss above 10¹⁹ within 200 steps.

**Why some directions are slow.** The same bowl's gentlest curvature is only about 0.24. Along
that direction, each step at η = 0.1 removes only about 0.1 × 0.24 ≈ 2.4% of the remaining
distance. That is why b took so long to settle in the example. The ratio between the steepest
and gentlest curvature (about 46 here) measures how long and narrow the valley is. The narrower
it is, the more steps training needs, because the learning rate is capped by the steep direction
but progress is limited by the gentle one.

```mermaid
flowchart TB
    S[pick learning rate η] --> Q{η compared with 2 / steepest curvature}
    Q -->|much smaller| SL[converges slowly: many epochs]
    Q -->|a bit smaller| OK[converges: may zigzag across the steep direction]
    Q -->|larger| DV[diverges: loss grows every step, then inf / nan]
```

*What to notice:* the safe learning rate is set by the steepest direction of the loss surface,
not by the average one.

#### Learning rate, measured

| learning rate | loss after 300 epochs | what happened |
|---|---|---|
| 0.0002 | 4.39 | too cautious: still descending |
| 0.002 | 3.89 | good |
| 0.009 | diverged | each step overshoots further, and the loss explodes to infinity |

Why 0.009 explodes: the loss surface is steepest along the distance feature (values up to
30), and a step larger than about 2 / (steepness) overshoots. Scaling features to similar
ranges (02.03) lets one learning rate work for all of them.

#### Why scaling matters

The curvature along a weight is proportional to the average of its feature's values squared:
the gradient formula multiplies by xᵢ, and the slope of that gradient multiplies by xᵢ again.
Distance in `main.py` ranges from 0.5 to 30 (hundreds of km), so its direction is steep and
forces a small learning rate. The bias's "feature" is effectively the constant 1, so its
direction is gentle and crawls at that small learning rate. **Standardizing** each feature
(subtract its mean, divide by its standard deviation, as in 01.10) makes every direction about
equally curved, turns the long valley into a round bowl, and lets a much larger learning rate
work. Experiment 1 measures this.

#### Convergence

Training has **converged** when further steps no longer reduce the loss in a meaningful way.
In practice you stop when the loss improves by less than a small **tolerance** between epochs
(Exercise 3's `tol`), when a maximum number of epochs is reached, or when the loss on held-out
data stops improving (early stopping, 02.06). Convergence means "at the bottom of *this*
bowl". It does not mean the model is good: step 2 below converges to a loss of 61.92 and stays
there.

### Batch, stochastic, and mini-batch gradient descent

`train()` computes the gradient from all 200 examples before every update. Two cheaper
estimates are common:

| Variant | Examples per update | Updates per epoch (n = 200) | Trade-off |
|---|---|---|---|
| **Batch** gradient descent | all n | 1 | exact gradient, smooth loss curve, slow per update on big data |
| **Stochastic** gradient descent (SGD) | 1 | 200 | very cheap updates, noisy path |
| **Mini-batch** gradient descent | a small batch, such as 32 | 7 (the last batch has 8) | the usual choice: fits GPU hardware, noise averages out |

The gradient from a random subset is a noisy but unbiased estimate of the full gradient: on
average it points the same way. With millions of examples, taking many cheap noisy steps
reaches a good region far sooner than a few exact ones. The noise also makes the loss curve
jagged, so you read trends, not individual values. Language models are trained with mini-batches
of millions of tokens. In common usage, "SGD" often means mini-batch gradient descent.

### Why it is designed this way

- **Why not solve for the answer directly?** For linear regression a closed-form solution exists
  (the least-squares solution that 02.03's `LinearRegression` computes). Its cost grows with
  the cube of the number of features, and it exists only for a few model types, such as
  linear models with squared error. Gradient descent needs only the gradient, works for any differentiable model, and
  scales to billions of parameters.
- **Why not try random changes and keep the good ones?** With d parameters there are d
  directions to try. The gradient gives the best direction for all of them from one calculation,
  at roughly the cost of one forward pass.
- **Why squared error instead of absolute error?** Squared error has a smooth gradient that
  shrinks as errors shrink, which makes steps naturally smaller near the bottom. Absolute error
  (MAE) is less sensitive to outliers but has a constant-size gradient and a sharp corner at
  zero. Experiment 3 compares them.

### Variants and related ideas

- **Momentum** keeps a running average of past gradients and steps along it, which damps the
  zigzag across narrow valleys.
- **Adam** adapts a separate step size for each parameter from the history of its gradients.
  It is the default optimizer for most deep learning, including LLMs (02.05).
- **Learning-rate schedules** start with a short **warmup** (a small rate that grows) and then
  decay the rate over training.
- **Regularization** adds a penalty on large weights to the loss, to reduce overfitting (02.06).
- **Cross-entropy loss** replaces MSE for classification. It is the loss used to train
  language models on next-token prediction (Module 03).

### Failure modes and limits

- **Divergence.** The loss grows each epoch and becomes `inf` or `nan`. Lower the learning rate
  or scale the features.
- **Too slow.** The loss falls steadily but hasn't flattened when training stops (the 0.0002
  row). Raise the learning rate, scale features, or train longer.
- **A plateau that isn't the floor.** A flat loss means "no more progress with these
  features", not "perfect". Compare with a baseline: the noise floor (2.25 here) or the loss of
  always predicting the average.
- **A missing feature.** No amount of training can learn from information the model doesn't
  receive (next subsection).
- **Local minima and saddle points.** On non-convex surfaces (neural networks), downhill can
  lead to a point that is low only locally. In practice, large networks find good-enough
  regions, but the guarantee from this lesson's bowl no longer holds.

#### A missing feature biases the model

With weight alone, the model can't see distance, so it folds distance's average effect
(about 0.9 × 15 ≈ 14) into the bias: b = 19.6 instead of the true 4.5. The loss stays at 61.9
however long you train. Missing features cause errors that more training can't fix.

### Training versus inference

Training ran 20,000 epochs, each one a pass over all 200 examples with a forward pass, a
gradient, and an update. Inference is one forward pass for one input. With the rounded learned
parameters, the quote for 7.5 kg over 1,200 km (12 hundred-km units) is
1.80 × 7.5 + 0.91 × 12 + 4.40 = 13.50 + 10.92 + 4.40 = 28.82 dollars, the `$28.82` in the
Run It output. For large models the ratio is the same idea at a vastly larger scale: training
takes weeks on thousands of GPUs, and each request then runs only the forward pass.

### Check your understanding

1. In the worked example after step 1, every error is positive. Without calculating, what sign
   will ∂MSE/∂w have, and will w go up or down?

   <details><summary>Answer</summary>

   Positive. Each term (ŷᵢ − yᵢ) · xᵢ is a positive error times a positive x, so the sum is
   positive. The update subtracts η times a positive number, so w goes down, as it does in
   step 2 (2.2667 to 2.0178).

   </details>

2. Compute the gradients at w = 2, b = 1 for the three-point data set. What does the result tell
   you?

   <details><summary>Answer</summary>

   Predictions are [3, 5, 7], all errors are 0, so both gradients are 0. A zero gradient means
   a flat spot; for this convex bowl it is the minimum, and the update leaves the parameters
   unchanged.

   </details>

3. A training run's loss goes 1,646 → 90,000 → 4 × 10⁹ → inf. What is happening, and name two
   fixes.

   <details><summary>Answer</summary>

   Divergence: the learning rate is above the stability threshold set by the steepest
   direction, so each step overshoots further. Lower the learning rate, or standardize the
   features so the steepest direction is less steep.

   </details>

4. Why does standardizing features let you use a larger learning rate?

   <details><summary>Answer</summary>

   The curvature along each weight grows with the square of its feature's values. A feature
   ranging up to 30 makes one direction very steep, which caps the safe learning rate for all
   parameters. After standardizing, all directions have similar curvature, so a larger single
   learning rate is safe for every one of them.

   </details>

5. You have 10 million training examples. Why is mini-batch gradient descent usually preferred
   over batch gradient descent?

   <details><summary>Answer</summary>

   Batch gradient descent computes the gradient over all 10 million examples for every single
   update. A mini-batch of, say, 32 gives a noisy but unbiased estimate of the same gradient at a
   tiny fraction of the cost, so you get hundreds of thousands of updates per epoch instead of
   one, and the batch size fits hardware memory.

   </details>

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
- **Adding the gradient instead of subtracting it.** `w += lr * grad` walks uphill; the loss rises every epoch even with a tiny learning rate. A sign error looks like divergence, so check the sign first.
- **Forgetting to apply the same scaling at inference.** If training used standardized features, every prediction must standardize its input with the *training* mean and standard deviation.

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
