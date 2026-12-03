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

## The Big Idea (Plain English)

One neuron is a tiny judge: it weighs a few pieces of evidence, adds them up, and gives a
verdict. A layer is a panel of judges looking at the same evidence from different angles. A
second layer weighs the panel's opinions to reach a final decision. Training works out how much
each judge should trust each piece of evidence, by checking which way each judge's trust should
move to reduce mistakes.

## Where You've Seen This

Every deep learning model, from image recognition to LLMs, is this structure scaled up. A
Transformer (03.05) is layers of matrix multiplies and nonlinearities trained with exactly this
backpropagation. Frameworks (02.05) compute the gradients for you, but understanding them
explains vanishing gradients, why initialization matters, and why some layers get normalized.

## How It Actually Works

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

### Activations

- **ReLU**(z) = max(0, z): cheap, and its gradient is 1 for positive inputs, so gradients flow well through many layers.
- **Sigmoid**(z) = 1 / (1 + e^(−z)): squashes to (0, 1), used for a final probability.

### Loss: binary cross-entropy

BCE = −mean( y·log(p) + (1 − y)·log(1 − p) )

If the true label is 1 and the model says p = 0.99, the loss is −log(0.99) ≈ 0.01. If it says
p = 0.01, the loss is −log(0.01) ≈ 4.6. Confident mistakes cost the most. Random guessing (p =
0.5) gives ln 2 ≈ 0.693, a useful reference point.

### Backpropagation, layer by layer

Work backward from the loss, multiplying local derivatives (the chain rule):

1. **Output.** For sigmoid with BCE the derivative simplifies neatly: ∂L/∂z2 = (p − y) / n.
2. **Second layer weights.** ∂L/∂W2 = hᵀ · ∂L/∂z2, and ∂L/∂b2 = the sum over examples.
3. **Back into the hidden layer.** ∂L/∂h = ∂L/∂z2 · W2ᵀ.
4. **Through ReLU.** ∂L/∂z1 = ∂L/∂h × (z1 > 0). The gradient passes only where the unit was active.
5. **First layer weights.** ∂L/∂W1 = xᵀ · ∂L/∂z1.

Every gradient has the same shape as the parameter it belongs to. Checking shapes catches most
bugs.

### Gradient check

For one parameter θ: (L(θ + ε) − L(θ − ε)) / 2ε with ε = 10⁻⁵. Step 3 compares five
parameters and the differences are around 10⁻¹². The hand-derived backprop is correct.

### Initialization

Weights start random, but not too large or too small. **He initialization** draws from a
normal distribution with variance 2 / (number of inputs), which keeps ReLU activations at a
stable scale from layer to layer. All-zero weights would make every hidden unit identical
forever.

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
