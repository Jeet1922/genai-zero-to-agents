# GenAI: Zero to Agents

[![CI](https://github.com/Jeet1922/genai-zero-to-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/Jeet1922/genai-zero-to-agents/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Content: CC BY 4.0](https://img.shields.io/badge/content-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

A hands-on course for experienced software developers who are new to AI and new to Python.
You start with Python itself, then learn how models learn, how language models and
Transformers work, and how to call LLMs well. From there you build retrieval-augmented
generation (RAG), tool-using agents, multi-agent systems, Model Context Protocol (MCP) servers
and clients, and Agent-to-Agent (A2A) integrations. At the end you have built an "Enterprise
Knowledge Assistant": hybrid-search RAG, a LangGraph agent whose tools come from an MCP server,
a specialist agent reached over A2A, a streaming FastAPI backend, evals, tracing, guardrails,
and a docker-compose deployment.

Every lesson runs on a laptop for free with a local model (Ollama). Cloud models are optional.

## Learning path

```mermaid
flowchart LR
    M00[00 Orientation] --> M01[01 Python for developers]
    M01 --> M02[02 AI foundations]
    M02 --> M03[03 Language models and Transformers]
    M03 --> M04[04 LLM APIs]
    M04 --> M05[05 Embeddings and vector search]
    M05 --> M06[06 RAG]
    M04 --> M07[07 Tool use]
    M06 --> M08[08 Agents]
    M07 --> M08
    M08 --> M09[09 Multi-agent systems]
    M07 --> M10[10 MCP]
    M09 --> M11[11 A2A]
    M10 --> M11
    M06 --> M12[12 Evals, observability, safety]
    M08 --> M12
    M03 --> M13[13 Customizing models]
    M12 --> M14[14 Production engineering]
    M11 --> M15[15 Capstone]
    M14 --> M15
    M13 -.optional.-> M15
```

Read the arrows as "needs". Modules 07 and 10 can start right after 04 if you want tools
before retrieval. Module 13 is optional for the capstone.

## Quickstart

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. uv installs
Python 3.12 for you.

```bash
git clone https://github.com/Jeet1922/genai-zero-to-agents.git && cd genai-zero-to-agents
make setup                 # or: uv sync
make doctor                # or: uv run python scripts/doctor.py
make run-lesson LESSON=00-orientation/01-how-to-use-this-course
```

No `make` (for example on Windows)? Every Makefile target is a one-line `uv` command; run
`make help` on any machine that has it, or read the [Makefile](Makefile).

## Modules

| # | Module | What you will build | Time | Runs on | Status |
|---|--------|---------------------|------|---------|--------|
| 00 | [Orientation & Environment](modules/00-orientation/README.md) | A working environment and a passing `make doctor` | 1 h | Local | Available |
| 01 | [Python for Experienced Developers](modules/01-python-for-developers/README.md) | A ticket-processing toolkit: Pydantic models, async HTTP client, FastAPI service, tests | 10 h | Local | Available |
| 02 | [What Is AI? Foundations](modules/02-ai-foundations/README.md) | A neural network from scratch in NumPy, then in PyTorch | 8 h | Local | Available |
| 03 | [Language Models and Transformers](modules/03-language-models/README.md) | A BPE tokenizer, attention, and a Transformer block from scratch | 10 h | Local | Available |
| 04 | [Working with LLM APIs](modules/04-llm-apis/README.md) | One provider interface over Ollama, OpenAI, and Anthropic, with structured output and retries | 7 h | Local (cloud optional) | Available |
| 05 | [Embeddings and Vector Search](modules/05-embeddings-vector-search/README.md) | Brute-force, HNSW, and hybrid (BM25 + vector) search | 5 h | Local (+ Docker for pgvector) | Available |
| 06 | [Retrieval-Augmented Generation](modules/06-rag/README.md) | A RAG pipeline by hand, measured, then rebuilt with a framework | 10 h | Local | Available |
| 07 | Tool Use and Function Calling | Validated, sandboxed tools the model can call | 4 h | Local | Planned |
| 08 | AI Agents | A ReAct agent from scratch, then LangGraph agents with memory and human approval | 9 h | Local | Planned |
| 09 | Multi-Agent Systems | A supervisor with specialist agents, plus failure-mode guards | 5 h | Local | Planned |
| 10 | Model Context Protocol | An MCP server over SQLite, a client, and a remote Docker deployment | 7 h | Local (+ Docker) | Planned |
| 11 | Agent-to-Agent Protocol | Two agents in different frameworks collaborating over A2A | 6 h | Local | Planned |
| 12 | Evaluation, Observability, Safety | An eval harness, tracing, and a prompt-injection defense | 6 h | Local (+ Docker) | Planned |
| 13 | Customizing Models | A LoRA fine-tune of a small model, and quantized local models | 5 h | CPU (reduced) or free Colab GPU | Planned |
| 14 | Production GenAI Engineering | A streaming FastAPI service with caching, rate limits, fallbacks, cost tracking | 7 h | Local (+ Docker) | Planned |
| 15 | Capstone: Enterprise Knowledge Assistant | The full system, in ten runnable milestones | 12 h | Local (+ Docker) | Planned |

Total: about 112 hours. Each module README breaks this down by lesson.

## How each lesson works

Every lesson folder contains:

- `README.md`: the lesson. A plain-English explanation, a real-world example, then the technical
  deep dive, a code walkthrough, experiments, exercises, common pitfalls, and curated references.
- `main.py`: the runnable example. Run it with `make run-lesson LESSON=<module>/<lesson>`.
- `exercises.py`: exercises with `TODO`s, easy to hard.
- `solutions/exercises.py`: reference solutions.
- `test_lesson.py`: tests that run offline. Check your own exercises with
  `uv run pytest modules/<module>/<lesson> --target=exercises`.

## Choosing a model provider

The default is a small local model through [Ollama](https://ollama.com/). To use a cloud model,
copy `.env.example` to `.env` and set `GENAI_PROVIDER=openai` or `GENAI_PROVIDER=anthropic`
plus the matching API key. Lesson code does not change; see `common/llm/`.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Code is released under the [MIT License](LICENSE). Lesson text, diagrams, and the original
documents in `data/` are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
