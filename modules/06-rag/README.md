# Module 06 — Retrieval-Augmented Generation (RAG)

Answering questions from your own documents: build a RAG pipeline by hand, then improve each
stage and measure the effect. Chunking, document loading, re-ranking, query transformation,
citations and grounding, evaluation with a golden set and LLM judges, and finally the same
pipeline rebuilt with a framework to see what it hides.

**Time:** about 10 hours · **Runs on:** local (Ollama) · **Install:** `make setup MODULE=06` (or `uv sync --inexact --group python --group llm --group nlp --group vector --group rag`), then `ollama pull qwen2.5:3b`

**About the sample output:** captured in CI with `qwen2.5:1.5b` and `all-MiniLM-L6-v2` on a
4-core CPU. A larger model answers better; the measurement method is what transfers.

## Learning objectives

By the end of this module you will be able to:

- Build a RAG pipeline end to end without a framework: load, chunk, embed, retrieve, prompt, generate, cite.
- Choose chunking and loading strategies by measuring retrieval on a golden set.
- Add a cross-encoder re-ranker and query transformations, and decide whether they pay for their cost.
- Force grounded, cited answers with a refusal policy, and check support automatically.
- Evaluate a RAG system at both the retrieval and generation stages, including the limits of LLM judges.
- Rebuild the pipeline with LangChain and explain what the framework does for you.

## Lessons

| ID | Lesson | What you build | Time | Requires |
|---|---|---|---|---|
| 06.01 | [RAG from Scratch](01-rag-from-scratch/README.md) | A cited RAG pipeline with no framework; closed-book vs RAG | 1 h 30 min | Local (Ollama) |
| 06.02 | [Chunking Strategies, Measured](02-chunking-strategies/README.md) | Four chunkers at three sizes, scored on retrieval | 1 h 15 min | Local |
| 06.03 | [Loading PDF, HTML, and Markdown](03-document-loading/README.md) | Loaders that keep structure and metadata, with cleaning | 1 h | Local |
| 06.04 | [Re-ranking with a Cross-Encoder](04-reranking/README.md) | Two-stage retrieve-then-rerank, measured | 1 h | Local |
| 06.05 | [Query Rewriting, Multi-Query, and HyDE](05-query-transformation/README.md) | Three query transformations compared on cost and recall | 1 h 15 min | Local (Ollama) |
| 06.06 | [Citations and Grounding](06-citations-and-grounding/README.md) | Grounded prompts, refusal, citation and quote checks | 1 h 15 min | Local (Ollama) |
| 06.07 | [Evaluating RAG](07-evaluating-rag/README.md) | An evaluation harness with metrics, LLM judges, and bias probes | 1 h 30 min | Local (Ollama) |
| 06.08 | [The Same Pipeline with LangChain](08-rag-with-a-framework/README.md) | A LangChain rebuild, compared line for line | 1 h | Local (Ollama) |

## Industry Reality Check

- **Established:** RAG as the default way to give LLMs private or fresh knowledge; chunking with metadata, hybrid retrieval, cross-encoder re-ranking, cited answers, and golden-set evaluation.
- **Emerging:** contextual chunk enrichment, agentic retrieval (Module 08.07), long-context models used alongside retrieval, and automated evaluation frameworks built on LLM judges.
- **Likely hype:** "RAG eliminates hallucination." It reduces it when retrieval finds the right text and the model is told to stay inside it; this module's runs show both kinds of failure still happen and must be measured.

## Next module

Module 07 — Tool Use and Function Calling.
