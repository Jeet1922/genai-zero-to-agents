# Module 02 — What Is AI? Foundations

How machines learn, from hand-written rules to a neural network trained with backpropagation,
and how to tell whether a model is actually good. Everything is built from scratch first, then
with the standard libraries (scikit-learn, PyTorch).

**Time:** about 8 hours · **Runs on:** local CPU (GPU optional) · **Install:** `make setup MODULE=02` (or `uv sync --inexact --group python --group ml`, about 250 MB including CPU PyTorch)

## Learning objectives

By the end of this module you will be able to:

- Place rules, machine learning, deep learning, and generative AI in one picture, and say what each is good for.
- Explain features, labels, loss, gradients, and gradient descent, and implement them in NumPy.
- Train and evaluate linear and logistic regression and a TF-IDF text classifier with scikit-learn.
- Build a neural network and backpropagation by hand, verify it with a gradient check, then rebuild it in PyTorch.
- Detect overfitting, use train/validation/test splits, and choose metrics and thresholds that match real costs.

## Lessons

| ID | Lesson | What you build | Time | Requires |
|---|---|---|---|---|
| 02.01 | [AI vs. ML vs. Deep Learning vs. Generative AI](01-ai-ml-dl-genai/README.md) | Rule-based and Naive Bayes ticket routers, tested on new phrasing | 40 min | Local |
| 02.02 | [How Machines Learn](02-how-machines-learn/README.md) | Gradient descent from scratch for a shipping-cost model | 1 h | Local |
| 02.03 | [Your First Model with scikit-learn](03-first-model-scikit-learn/README.md) | Linear and logistic regression, and a TF-IDF ticket router | 1 h | Local |
| 02.04 | [A Neural Network from Scratch](04-neural-network-from-scratch/README.md) | A 2-layer network with hand-written backprop and a gradient check | 1 h 30 min | Local |
| 02.05 | [The Same Network in PyTorch](05-pytorch-network/README.md) | Autograd verified against 02.04, a full training loop | 1 h | Local (GPU optional) |
| 02.06 | [Overfitting, Splits, and Evaluation Metrics](06-overfitting-and-evaluation/README.md) | Overfitting curves, a confusion matrix, threshold trade-offs | 1 h | Local |

## Industry Reality Check

- **Established:** gradient-based training, held-out evaluation, and classic models (linear, trees, Naive Bayes) as baselines. Most production ML on structured data is still classic ML.
- **Emerging:** using LLMs and their embeddings as drop-in classifiers or features. Module 04.05 compares prompting an LLM with the trained classifiers from this module on the same tickets.
- **Likely hype:** "deep learning always wins." On the 569-example tumor dataset, logistic regression matched or beat the neural network. Depth pays off with large data and unstructured inputs like text, images, and audio, which is exactly where Module 03 goes next.

## Next module

[Module 03 — Language Models and Transformers](../03-language-models/README.md)
