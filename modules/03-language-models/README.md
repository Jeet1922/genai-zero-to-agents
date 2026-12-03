# Module 03 — Language Models and Transformers

What a large language model actually is, built up from the pieces: tokens, embeddings,
next-token prediction, attention, the Transformer, decoding, and the training pipeline that
turns a text predictor into an assistant. Every core idea is implemented from scratch before
you use a real model.

**Time:** about 10 hours · **Runs on:** local CPU · **Install:** `make setup MODULE=03` (or `uv sync --inexact --group python --group ml --group nlp`); lessons 03.02 and 03.06 download a 90 MB and a 270 MB model once

## Learning objectives

By the end of this module you will be able to:

- Explain tokenization and BPE, and estimate cost and context usage in tokens.
- Explain embeddings and cosine similarity, and use them to classify text by meaning.
- Define language models, generate from them, and measure them with perplexity.
- Implement attention and a small decoder-only Transformer, and train it.
- Run an open model locally, use chat templates, and control decoding with temperature, top-k, and top-p.
- Describe pretraining, SFT, RLHF/DPO, and reasoning models, and the behaviors each produces.

## Lessons

| ID | Lesson | What you build | Time | Requires |
|---|---|---|---|---|
| 03.01 | [Text as Numbers: Tokenization](01-tokenization/README.md) | Byte-level BPE from scratch; token cost estimates | 1 h | Local |
| 03.02 | [Embeddings and Cosine Similarity](02-embeddings/README.md) | An embedding classifier: 92% on new phrasing vs. 50% for word counts | 1 h | Local (90 MB model) |
| 03.03 | [From N-grams to Neural Language Models](03-ngrams-to-neural-lm/README.md) | N-gram and neural next-word models with perplexity | 1 h | Local |
| 03.04 | [Attention from Scratch](04-attention-from-scratch/README.md) | Scaled dot-product and multi-head attention in NumPy | 1 h 15 min | Local |
| 03.05 | [The Transformer Architecture End-to-End](05-transformer-architecture/README.md) | A 106k-parameter GPT trained on CPU | 1 h 30 min | Local |
| 03.06 | [Running a Small Open Model Locally](06-running-a-local-model/README.md) | SmolLM2-135M: next-token probabilities, a greedy loop, chat templates | 45 min | Local (270 MB model) |
| 03.07 | [Sampling: Temperature, Top-k, Top-p](07-sampling/README.md) | The full decoding pipeline | 40 min | Local |
| 03.08 | [How Modern LLMs Are Trained](08-how-llms-are-trained/README.md) | The losses of pretraining, SFT, reward models, and DPO | 1 h | Local |

## Industry Reality Check

- **Established:** decoder-only Transformers trained on next-token prediction, then instruction-tuned and preference-tuned, are what every chat model is. BPE tokenization and token-based pricing are universal.
- **Emerging:** reasoning models, mixture-of-experts architectures, long-context attention variants, and small open models that run on laptops.
- **Likely hype:** claims that models "understand" or "think" in a human sense, and claims that they "just predict the next word" so can't do anything interesting. Both are slogans. The useful question for an engineer is what the model does reliably on your task, which Modules 04–12 teach you to measure.

## Next module

[Module 04 — Working with LLM APIs](../04-llm-apis/README.md)
