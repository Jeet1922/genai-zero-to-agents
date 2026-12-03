# 02.04 — A Neural Network from Scratch
> Prerequisites: [02.03](../03-first-model-scikit-learn/README.md) | Time: 1 h 30 min | Requires: local
> Library versions: numpy 2.5.5, scikit-learn 1.9.1 (dataset and split only)

## Learning Objectives

You will be able to:

1. Compute a neuron's output: weighted sum, then a nonlinear activation.
2. Implement the forward pass of a two-layer network with matrix operations.
3. Explain binary cross-entropy loss and why it pairs with a sigmoid output.
4. Derive and implement backpropagation with the chain rule, and verify it with a numerical gradient check.
5. Train the network and evaluate it on held-out data.

## Connecting to What You Know

A neural network is a pipeline of simple, differentiable functions: matrix multiply, add bias,
apply an activation, repeat. **Backpropagation** is how you find each parameter's gradient
through that pipeline. It is the chain rule from calculus, applied stage by stage from the
output back to the input, reusing intermediate values cached during the forward pass. A
**gradient check** is a unit test for that math: compare your derivative with a brute-force
finite-difference estimate.

Two more software anchors:

- **The forward pass is a request going through middleware; backprop is the error report going
  back.** Each layer receives input, transforms it, and passes it on. On the way back, each layer
  receives "how much the final loss changes per unit of my output" and turns it into "per unit of
  my input" and "per unit of my own parameters".
- **The cache is memoization.** Backprop needs values computed on the way forward (`x`, `z1`,
  `h`). Storing them in `cache` instead of recomputing them is the same trade as any memo table:
  memory for time. This is why training a large model needs far more memory than running it.

## The Big Idea (Plain English)

Picture a bank deciding whether to approve a loan. At the first level sit a few junior analysts.
Each one reads the same application (income, debt, years employed) and forms a narrow opinion:
one cares mostly about debt relative to income, another about job stability. Each analyst
weighs the facts with personal weights, adds them up, and if the total is below some bar simply
says nothing. That is one **neuron**: a weighted sum followed by a simple rule (an
**activation**). The junior analysts together form a **layer**.

Above them sits a manager. The manager never reads the application; she reads only the analysts'
opinions, weighs them, and outputs a final probability of repayment. That is the **output
layer**. Because analysts can stay silent, the manager can learn combinations like "trust the
stability analyst only when the debt analyst is also positive", which no single weighted sum
could express.

Now the bank reviews last year's loans and finds a bad decision. Who should change their habits,
and by how much? The manager first adjusts how much she trusts each analyst, in proportion to how
loud each analyst was. Then she sends back a note to each analyst who spoke: "your opinion pushed
us the wrong way by this much". Each analyst then adjusts the weight on each fact in proportion to
how big that fact was on the application. Analysts who stayed silent get no note and change
nothing. That backward flow of blame is **backpropagation**, and doing it over thousands of loans
in small steps is training.

Where the analogy breaks down: real analysts reason and talk to each other; neurons only add
and clip numbers. Nobody assigns roles ("debt analyst") in advance; specializations emerge from
random starting weights and are often impossible to name. And the blame is not a judgement: it is
an exact derivative, computed by the chain rule, so every parameter's adjustment is precise.

## Where You've Seen This

Every deep learning model, from image recognition to LLMs, is this structure scaled up. A
Transformer (03.05) is layers of matrix multiplies and nonlinearities trained with exactly this
backpropagation. Frameworks (02.05) compute the gradients for you, but understanding them
explains vanishing gradients, why initialization matters, and why some layers get normalized.

## How It Actually Works

### The problem

Logistic regression from 02.03 draws one straight fence. Many real problems need a bent one.
The classic example is "exclusive or": output 1 when exactly one of two inputs is 1. The points
(0, 0) and (1, 1) are class 0, and (0, 1) and (1, 0) are class 1. No single straight line
separates them. You could invent extra features by hand (x₁·x₂, x₁²), but for 30 tumor
measurements, or the pixels of an image, nobody knows which combinations to invent.

A neural network learns those combinations itself. The hidden layer computes new features from
the inputs, and the output layer is a logistic regression on top of those learned features. The
price is that there is no longer a formula for the best weights, and the gradient of the loss
with respect to a first-layer weight passes through several functions. Working that gradient out
correctly, for hundreds or billions of weights, is the job of backpropagation.

### Intuition, built step by step

1. **One neuron = logistic regression.** z = w · x + b, then an activation. With a sigmoid
   activation this is exactly 02.03's model.
2. **Many neurons side by side = one matrix multiply.** Sixteen neurons reading the same 30
   inputs means sixteen weight vectors. Stack them as the columns of a 30 × 16 matrix W1 and all
   sixteen weighted sums come out of one product: x @ W1.
3. **A nonlinearity between layers is essential.** Two linear steps collapse into one. With one
   input: first layer 2x + 1, second layer 3·(first) + 4 = 6x + 7, which is just another line.
   Clipping negative values to zero (ReLU) between the layers prevents the collapse.
4. **Stack a second layer** that reads the sixteen hidden values and outputs one probability.
5. **Measure the error** with binary cross-entropy, the same log loss as 02.03.
6. **Find each weight's gradient** by walking backward: the loss depends on p, p depends on z2,
   z2 depends on W2 and h, h depends on z1, z1 depends on W1. Multiply the local derivatives
   along that path (the **chain rule**).
7. **Update every weight** a small step against its gradient, as in 02.02, and repeat.

### The network

```mermaid
flowchart LR
    X["x: 30 measurements"] -->|"z1 = x @ W1 + b1<br/>(30x16)"| H["h = ReLU(z1)<br/>16 hidden units"]
    H -->|"z2 = h @ W2 + b2<br/>(16x1)"| P["p = sigmoid(z2)<br/>P(benign)"]
    P --> L["loss = BCE(p, y)"]
```

*What to notice:* 513 parameters in total (30·16 + 16 + 16·1 + 1). Without the ReLU in the
middle, two linear layers collapse into one linear layer, so the nonlinearity is what makes
depth useful.

### Precise definition

For a batch of n examples with d inputs and k hidden units (here d = 30, k = 16):

| symbol | shape | meaning |
|---|---|---|
| x | (n, d) | input batch, one row per tumor, standardized |
| W1, b1 | (d, k), (k,) | first-layer weights and biases |
| z1 = x @ W1 + b1 | (n, k) | **pre-activations**: each hidden unit's weighted sum |
| h = ReLU(z1) | (n, k) | hidden **activations** |
| W2, b2 | (k, 1), (1,) | output-layer weights and bias |
| z2 = h @ W2 + b2 | (n, 1) | output logit |
| p = σ(z2) | (n,) | predicted P(benign) |
| y | (n,) | true labels, 0 or 1 |

`@` is Python's matrix-multiply operator. Adding b1 (shape (k,)) to an (n, k) matrix uses
**broadcasting**: NumPy adds the same bias row to every example.

#### Activations

- **ReLU**(z) = max(0, z) (rectified linear unit). Its derivative is 1 for z > 0 and 0 for
  z < 0 (the code uses 0 at exactly 0). Cheap, and it passes gradients through unchanged where
  active.
- **Sigmoid** σ(z) = 1 / (1 + e^(−z)) squashes to (0, 1). Its derivative is σ(z)·(1 − σ(z)),
  which is at most 0.25 (at z = 0). Used here only for the final probability.

#### Loss: binary cross-entropy

BCE = −(1/n) Σᵢ [ yᵢ·ln(pᵢ) + (1 − yᵢ)·ln(1 − pᵢ) ]

If the true label is 1 and the model says p = 0.99, the loss is −ln(0.99) ≈ 0.01. If it says
p = 0.01, the loss is −ln(0.01) ≈ 4.6. Confident mistakes cost the most. Random guessing (p =
0.5) gives ln 2 ≈ 0.693, a useful reference point. `bce()` clips p into [10⁻¹², 1 − 10⁻¹²]
first, because ln(0) is minus infinity.

#### Backpropagation, layer by layer

The notation ∂L/∂W means "how much the loss L changes per unit change of W", with one entry
per entry of W. Work backward from the loss, multiplying local derivatives (the chain rule):

1. **Output.** ∂L/∂p = −y/p + (1 − y)/(1 − p) for one example, and ∂p/∂z2 = p(1 − p).
   Multiplied, these simplify to p − y. Averaged over the batch: ∂L/∂z2 = (p − y) / n. This tidy
   result is the main reason sigmoid outputs are paired with cross-entropy.
2. **Second layer weights.** z2 = h @ W2 + b2, so ∂L/∂W2 = hᵀ @ ∂L/∂z2 (shape (k, 1)), and
   ∂L/∂b2 = the sum of ∂L/∂z2 over examples. A weight's gradient is "the error at its output
   times the input it multiplied".
3. **Back into the hidden layer.** ∂L/∂h = ∂L/∂z2 @ W2ᵀ (shape (n, k)). Each hidden unit
   receives the output error scaled by its outgoing weight.
4. **Through ReLU.** ∂L/∂z1 = ∂L/∂h × (z1 > 0), element by element. The gradient passes only
   where the unit was active.
5. **First layer weights.** ∂L/∂W1 = xᵀ @ ∂L/∂z1 (shape (d, k)), and ∂L/∂b1 = the column sums
   of ∂L/∂z1.

Every gradient has the same shape as the parameter it belongs to. Checking shapes catches most
bugs.

#### The update

Gradient descent then moves every parameter against its gradient: θ ← θ − η · ∂L/∂θ, where θ
("theta") stands for any parameter and η ("eta") is the learning rate (0.5 in `train()`).

```mermaid
sequenceDiagram
    participant F as forward()
    participant C as cache
    participant B as backward()
    participant S as step()
    F->>C: store x, z1, h
    F->>B: p
    B->>B: dz2 = (p - y) / n
    B->>B: grads for w2, b2 from h and dz2
    B->>B: dh = dz2 @ w2.T, then mask where z1 is positive
    C-->>B: x, z1, h
    B->>B: grads for w1, b1 from x and dz1
    B->>S: grads
    S->>S: param = param - lr * grad
```

*What to notice:* backward() never recomputes the forward pass; it reads the cached values, which
is why one backward pass costs about as much as one or two forward passes.

### Worked example by hand

A network with 2 inputs, 2 hidden ReLU units, and 1 sigmoid output, trained on one example.

**Inputs and parameters**

- x = [1.0, 2.0], true label y = 1
- W1 = [[0.5, −0.6], [0.2, 0.1]] (row i = input i, column j = hidden unit j), b1 = [0.1, 0.0]
- W2 = [0.8, −0.5] (one weight per hidden unit), b2 = −0.3

**Forward pass**

| quantity | computation | value |
|---|---|---|
| z1, unit 1 | 1.0 × 0.5 + 2.0 × 0.2 + 0.1 | 1.0 |
| z1, unit 2 | 1.0 × (−0.6) + 2.0 × 0.1 + 0.0 | −0.4 |
| h | ReLU(z1) | [1.0, 0.0] |
| z2 | 1.0 × 0.8 + 0.0 × (−0.5) − 0.3 | 0.5 |
| p | σ(0.5) = 1 / (1 + e^(−0.5)) | 0.6225 |
| loss | −ln(0.6225) | 0.4741 |

Hidden unit 2 is silent (its pre-activation is negative), like the analyst who said nothing.

**Backward pass** (n = 1, so no division)

| step | computation | value |
|---|---|---|
| ∂L/∂p | −y / p = −1 / 0.6225 | −1.6065 |
| ∂p/∂z2 | p(1 − p) = 0.6225 × 0.3775 | 0.2350 |
| ∂L/∂z2 | −1.6065 × 0.2350, which equals p − y | −0.3775 |
| ∂L/∂W2 | h × ∂L/∂z2 = [1.0, 0.0] × (−0.3775) | [−0.3775, 0.0] |
| ∂L/∂b2 | ∂L/∂z2 | −0.3775 |
| ∂L/∂h | ∂L/∂z2 × W2 = −0.3775 × [0.8, −0.5] | [−0.3020, 0.1888] |
| ∂L/∂z1 | ∂L/∂h × (z1 > 0) = [−0.3020, 0.1888] × [1, 0] | [−0.3020, 0.0] |
| ∂L/∂W1, row for x₁ = 1.0 | 1.0 × [−0.3020, 0.0] | [−0.3020, 0.0] |
| ∂L/∂W1, row for x₂ = 2.0 | 2.0 × [−0.3020, 0.0] | [−0.6041, 0.0] |
| ∂L/∂b1 | ∂L/∂z1 | [−0.3020, 0.0] |

Read the signs: all non-zero gradients are negative, so increasing those parameters lowers the
loss. That makes sense, because the model said 0.62 and the truth is 1, so it should push p up.
Hidden unit 2 gets no gradient at all: ReLU's mask blocked it, even though ∂L/∂h for it was
0.1888. The input x₂ = 2.0 doubles the gradient on its weight, because that weight's effect on
z1 is twice as large.

**One update with learning rate η = 0.5**

| parameter | old | − η × gradient | new |
|---|---|---|---|
| W2, unit 1 | 0.8 | − 0.5 × (−0.3775) | 0.9888 |
| b2 | −0.3 | − 0.5 × (−0.3775) | −0.1112 |
| W1[x₁, unit 1] | 0.5 | − 0.5 × (−0.3020) | 0.6510 |
| W1[x₂, unit 1] | 0.2 | − 0.5 × (−0.6041) | 0.5020 |
| b1, unit 1 | 0.1 | − 0.5 × (−0.3020) | 0.2510 |

The other parameters keep their values. Re-running the forward pass with the new parameters
gives z1 for unit 1 = 1.9061, z2 = 1.7735, p = 0.8549, and a loss of 0.1568, down from 0.4741. One
step cut the loss by two thirds on this example.

**Numerical gradient check for W2, unit 1**

Nudge the weight by ε = 0.0001 in each direction and recompute the loss:

- L(0.8001) = 0.474039231
- L(0.7999) = 0.474114739
- (0.474039231 − 0.474114739) / 0.0002 = −0.000075508 / 0.0002 = −0.3775

That matches backprop's −0.3775. The same check on W1[x₁, unit 1] gives −0.3020. This is the
**central difference**: (L(θ + ε) − L(θ − ε)) / 2ε. It is accurate but needs two full forward
passes per parameter, so for 513 parameters it costs 1,026 forward passes per gradient, against
one backward pass for backprop. That is why you use it only as a test.

### Gradient check in the run

Step 3 compares five parameters on a batch of 32 examples with ε = 10⁻⁵, and the differences are
between 5.1e-13 and 2.5e-12. Finite-difference and floating-point rounding error alone produce
differences of that size, so the hand-derived backprop is correct. A real bug (a missing `/ n`, a
missing ReLU mask, a transposed matrix) usually produces differences many orders of magnitude
larger.

### Initialization

Weights start random, but not too large or too small. **He initialization** draws from a
normal distribution with variance 2 / (number of inputs), which keeps ReLU activations at a
stable scale from layer to layer. For W1 with 30 inputs the standard deviation is √(2/30) =
0.258; for W2 with 16 inputs it is √(2/16) = 0.354. The 2 compensates for ReLU zeroing about half
the units. All-zero weights would make every hidden unit identical forever: they would compute
the same output, receive the same gradient, and get the same update, a problem called
**symmetry**. Random starts break it.

### Vanishing gradients and why ReLU

Backprop multiplies one local derivative per layer. A sigmoid's derivative is at most 0.25. Stack
10 sigmoid layers and the gradient reaching the first layer is multiplied by at most
0.25¹⁰ ≈ 0.00000095, before the weights are even considered. The early layers then barely
learn. This is the **vanishing gradient** problem, and it held back deep networks for years. The
opposite, **exploding gradients**, happens when the per-layer factors are larger than 1 and the
product blows up.

ReLU's derivative is exactly 1 wherever the unit is active, so it does not shrink the gradient by
itself. Combined with He initialization, which keeps each layer's output scale stable, that lets
gradients reach early layers in deep networks. ReLU is also just a comparison, far cheaper than
an exponential.

### Why it is designed this way

- **Backprop rather than numerical gradients**: one backward pass gives every gradient for
  roughly the cost of a forward pass. Finite differences need two forward passes per parameter,
  which is hopeless at millions of parameters.
- **Sigmoid with cross-entropy rather than squared error**: the pair gives the clean output
  gradient p − y. With squared error, the gradient is multiplied by p(1 − p), which is nearly 0
  when the model is confidently wrong, so learning stalls exactly when it should be fastest.
- **ReLU in hidden layers rather than sigmoid or tanh**: no saturation for positive inputs, and
  cheap. Sigmoid stays at the output because there we need a probability.
- **Matrix form rather than loops over neurons**: one `@` per layer runs in optimized native code
  and maps directly onto GPUs.
- **Full-batch gradient descent here**: with 455 examples, every step can use all of them. 02.05
  switches to mini-batches, which is what large datasets require.

### Variants and related ideas

- **Deeper networks**: more hidden layers, each with the same five backprop steps.
- **Other activations**: tanh (exercise 1), leaky ReLU (a small slope for z < 0 to avoid dead
  units), and GELU, the smooth ReLU-like activation used in Transformers (03.05).
- **Softmax output with cross-entropy** for more than two classes (exercise 2). The output
  gradient is again "probabilities minus one-hot labels".
- **Automatic differentiation** (02.05): frameworks build the backward pass for you from the
  forward code.
- **Normalization layers and residual connections**: later techniques that keep gradients healthy
  in very deep networks; you will meet both inside the Transformer.
- **Regularization for networks**: weight decay (the L2 penalty from 02.03), dropout (02.05), and
  early stopping (02.06).

### Failure modes and limits

- **Overfitting on small data.** The run shows a training loss of 0.0076 against a test loss of
  0.1171, and 0.956 test accuracy against logistic regression's 0.982 in 02.03. 513 parameters
  for 455 examples is plenty of room to memorize.
- **Dead ReLUs.** If a unit's pre-activation is negative for every example, its gradient is
  always 0 and it never recovers. A learning rate that is too high can kill many units at once.
  Spot it by counting units whose activation is 0 across the whole batch.
- **Learning rate too high or too low.** Too high and the loss jumps around or becomes `nan`; too
  low and it barely moves. Watch the loss curve.
- **Saturated sigmoid.** Unscaled inputs make z2 huge, p becomes exactly 0.0 or 1.0, and the loss
  hits the clip limit. Standardize inputs.
- **Silent math bugs.** A wrong gradient often still lowers the loss, just more slowly. Only a
  gradient check proves the derivative is right.
- **Not interpretable.** The hidden units' meanings are not designed; reading them is a research
  field of its own.

When not to use it: for small tabular datasets, logistic regression or gradient-boosted trees are
usually as accurate, faster, and easier to explain, as this lesson's own results show.

### Check your understanding

1. Why does removing the ReLU turn this network back into a linear model?

   <details><summary>Answer</summary>

   Without it, z2 = (x @ W1 + b1) @ W2 + b2 = x @ (W1 @ W2) + (b1 @ W2 + b2). That is one weight
   matrix and one bias, so the two layers express exactly the same functions as one linear layer.

   </details>

2. In the worked example, hidden unit 2's ∂L/∂h was 0.1888, yet its incoming weights got zero
   gradient. Why?

   <details><summary>Answer</summary>

   Its pre-activation z1 was −0.4, so ReLU output 0 and ReLU's derivative there is 0. The chain rule
   multiplies by that 0, so no gradient reaches W1's second column or b1's second entry for this
   example.

   </details>

3. With sigmoid output and BCE, what is ∂L/∂z2 for one example where p = 0.9 and y = 0? Which way
   will the update move z2?

   <details><summary>Answer</summary>

   p − y = 0.9. The gradient is positive, so gradient descent lowers z2, which lowers p toward the
   true label 0.

   </details>

4. Your gradient check shows differences around 10⁻² for W1 but 10⁻¹² for W2. Where is the bug
   most likely?

   <details><summary>Answer</summary>

   In the part of backward() after W2's gradient: computing ∂L/∂h, the ReLU mask, or ∂L/∂W1 (for
   example a missing mask or a transposed x). W2's gradient is correct, so the output step is
   fine.

   </details>

5. Why do ten stacked sigmoid layers train poorly while ten ReLU layers can train well?

   <details><summary>Answer</summary>

   Each sigmoid layer multiplies the backward gradient by at most 0.25, so after ten layers it is at
   most about 10⁻⁶ of its size and the early layers barely change. ReLU's derivative is 1 where
   active, so the gradient is not shrunk by the activation.

   </details>

## Code Walkthrough

- `TwoLayerNet` is a dataclass holding four arrays. `create()` applies He initialization with a seeded generator.
- `forward()` returns the probabilities and a `cache` of intermediate values (`x`, `z1`, `h`) that `backward()` needs.
- `backward()` implements the five steps above in seven lines.
- `numerical_grad()` temporarily nudges one parameter in place, measures the loss twice, and restores it.
- `load_data()` standardizes using **training** statistics only.
- `train()` runs full-batch gradient descent with learning rate 0.5 for 500 epochs.

## Run It

```bash
uv run python modules/02-ai-foundations/04-neural-network-from-scratch/main.py
```

Output (captured in CI):

```text
[Step 2] Data: 569 tumors, 30 measurements each
------------------------------------------------------------------------
  train / test                 455 / 114
  network                      30 inputs -> 16 ReLU -> 1 sigmoid
  parameters                   513
  loss before training         0.752 (random guessing is ln 2 = 0.693)

[Step 3] Gradient check: hand-derived backprop vs. numerical estimate
------------------------------------------------------------------------
  parameter  backprop   numerical  difference
  ---------  ---------  ---------  ----------
  w1[0, 0]   +0.030700  +0.030700  1.4e-12
  w1[7, 3]   +0.003079  +0.003079  1.7e-12
  b1[5]      -0.011400  -0.011400  1.2e-12
  w2[2, 0]   -0.062594  -0.062594  2.5e-12
  b2[0]      -0.245595  -0.245595  5.1e-13

[Step 4] Train with gradient descent
------------------------------------------------------------------------
  epoch  training loss
  -----  -------------
  0      0.7524
  100    0.0386
  200    0.0235
  300    0.0150
  400    0.0104
  500    0.0076

[Step 5] Evaluate on data the network never saw
------------------------------------------------------------------------
  test accuracy                0.956
  test loss                    0.1171
  confidently wrong (>90%)     2
```

The training loss keeps falling (0.0076) while the test loss is fifteen times higher (0.117):
the network is starting to memorize. 02.06 is about exactly this gap. Plain logistic regression
scored 0.982 on a similar split in 02.03, a reminder that more layers aren't automatically
better on small data.

## Experiment

1. Remove the ReLU (`h = z1`). Does the network still learn? Compare test accuracy with logistic regression from 02.03.
2. Initialize all weights to zero. What happens to the hidden units, and to the loss?
3. Break `backward()` on purpose (for example, drop the `/ n`). Does the gradient check catch it?
4. Train for 5,000 epochs and print the test loss every 500. When does it start rising?
5. Change the hidden size to 2 and to 128. How do the parameter count and test accuracy change?

## Exercises

Open `exercises.py`.

1. **Easy:** `tanh_and_grad(z)`: an activation and its derivative.
2. **Medium:** `softmax(logits)`: numerically stable, row-wise. LLMs apply this over a vocabulary of about 100,000 tokens to pick the next word (03.07).
3. **Hard:** `linear_layer_backward(x, w, grad_out)`: the backward pass of any dense layer. The test checks all three gradients numerically.

```bash
uv run pytest modules/02-ai-foundations/04-neural-network-from-scratch --target=exercises
```

## Common Pitfalls

- **Shape bugs.** Check that each gradient's shape equals its parameter's shape. `(n,)` vs `(n, 1)` broadcasting silently produces `(n, n)` arrays.
- **Forgetting the activation's derivative.** ReLU's gradient is zero for negative inputs; omit the mask and backprop is wrong.
- **`log(0)`.** Clip probabilities before taking logs (`np.clip(p, 1e-12, 1 - 1e-12)`).
- **Unscaled inputs.** Large raw features saturate the sigmoid and stall learning.
- **Judging by training loss.** It always goes down. Watch held-out loss.
- **Zero or identical initial weights.** Every hidden unit then gets the same gradient and stays a copy of the others. Use random (He) initialization.
- **Gradient check in float32 or with a large ε.** Low precision or ε = 0.1 produces differences that look like bugs. Check in float64 with ε around 10⁻⁵, as `numerical_grad()` does.

## Industry Reality Check

- **Established:** backpropagation with gradient descent trains every neural network in production. Nobody hand-writes it for real models, but everybody debugs with this mental model.
- **Emerging:** interpretability research that inspects what individual neurons and layers in large models represent.
- **Likely hype:** "neural networks work like the brain." The loose inspiration is real; the mechanics (matrix multiplies, backprop) are not how neurons learn.

## Key Takeaways

- A neuron computes a weighted sum plus bias, then a nonlinearity. Layers are matrix multiplies.
- Nonlinear activations are what make stacking layers useful.
- Backprop applies the chain rule backward, reusing values cached in the forward pass.
- A gradient check (central finite differences) is the unit test for backprop.
- Watch the gap between training and test loss: here 0.0076 vs. 0.117.

## Go Deeper

- 🎥 **Neural Networks: Zero to Hero, lecture 1: building micrograd**, Andrej Karpathy (Intermediate). Builds backprop from scratch, the best follow-up to this lesson. [youtube.com](https://www.youtube.com/watch?v=VMj-3S1tku0)
- 🎥 **Backpropagation calculus**, 3Blue1Brown (Beginner). The chain rule through a network, visualized. [youtube.com](https://www.youtube.com/watch?v=tIeHLnjs5U8)
- 📘 **Neural Networks and Deep Learning**, Michael Nielsen (Intermediate). A free online book that derives backprop carefully, with code. [neuralnetworksanddeeplearning.com](http://neuralnetworksanddeeplearning.com/)
- 📄 **Delving Deep into Rectifiers**, He et al., 2015 (Advanced). The paper behind He initialization. [arxiv.org](https://arxiv.org/abs/1502.01852)

## Next

[02.05 — The Same Network in PyTorch](../05-pytorch-network/README.md)
