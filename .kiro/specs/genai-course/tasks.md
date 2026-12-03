# Implementation Plan

Every lesson sub-task below includes the **standard lesson steps**, which are not repeated per task:

1. Check current stable versions and APIs of the libraries the lesson uses; record them in the README header.
2. Write `README.md` (full template), `main.py`, `exercises.py`, `solutions/exercises.py`, `test_lesson.py`.
3. Run `main.py` in the terminal; paste real (trimmed) output into "Run It".
4. Run `uv run pytest <lesson dir>` (offline, FakeLLM) and `ruff check` / `ruff format --check`.
5. Verify every Go Deeper link by fetching it, or mark it `(link unverified)`.
6. Run `scripts/check_structure.py` and `scripts/check_language_mentions.py` on the lesson.

A lesson sub-task is checked only when all six steps pass. Each module ends with a wrap-up task:
module README (lesson table, time, Industry Reality Check), root README module table row,
full `make lint test`, Conventional Commit, push.

---

- [ ] 0. Approval gate
  - [x] 0.1 Write `requirements.md`, `design.md`, `tasks.md`
  - [x] 0.2 Write steering files: `product.md`, `tech.md`, `structure.md`, `content-quality.md`
  - [ ] 0.3 Owner approves spec and steering, and decides how to handle the sandbox network limits (design §8)
  - [ ] 0.4 Owner provides `<YOUR_GITHUB_REPO_URL>` or approves `gh repo create <user>/genai-zero-to-agents --public`

- [ ] 1. Repository skeleton and shared infrastructure
  - [ ] 1.1 `git init -b main`; `.gitignore`, `.python-version`, `LICENSE` (MIT), `.env.example`, `CONTRIBUTING.md`
    - _Requirements: 1.1, 1.7, 1.8, 11.1_
  - [ ] 1.2 `pyproject.toml` with all dependency groups (versions checked), ruff/mypy/pytest config, CPU torch index; generate and commit `uv.lock`
    - _Requirements: 1.2–1.5, 8.1_
  - [ ] 1.3 `common/config.py`, `common/errors.py`, `common/utils.py`
    - _Requirements: 2.4–2.6_
  - [ ] 1.4 `common/llm/`: `base.py`, `fake.py`, `ollama.py`, `openai.py`, `anthropic.py`, `structured.py`, embedders, `factory.py`; unit tests for FakeLLM, factory, structured retry, and provider message translation (mocked SDK clients)
    - _Requirements: 2.1–2.8_
  - [ ] 1.5 Root `conftest.py` (`lesson_file`, `exercise_module`, `--target`, markers, fakes)
    - _Requirements: 6.1–6.4_
  - [ ] 1.6 `scripts/doctor.py` with tests (mocked environment)
    - _Requirements: 3.1–3.5_
  - [ ] 1.7 `scripts/check_links.py`, `scripts/check_structure.py`, `scripts/check_language_mentions.py`, `scripts/build_sample_db.py`, with tests
    - _Requirements: 4.2, 4.3, 4.7, 9.3_
  - [ ] 1.8 `Makefile` (`setup`, `doctor`, `test`, `lint`, `run-lesson`, `links`, `clean`)
    - _Requirements: 1.3, 1.4, 1.6_
  - [ ] 1.9 `.github/workflows/ci.yml` (+ weekly link-check workflow)
    - _Requirements: 6.5_
  - [ ] 1.10 `data/`: company docs, golden Q&A, support tickets generator, tiny corpus, `LICENSES.md`
  - [ ] 1.11 Root README (pitch, Mermaid path, quickstart ≤ 5 commands, module table skeleton, badge, license, contributing)
    - _Requirements: 1.9_
  - [ ] 1.12 Verify `make lint test` passes; commit `chore: repository skeleton and shared infrastructure`; push; set repo description and topics
    - _Requirements: 11.2, 11.3, 11.5_

- [ ] 2. Module 00 — Orientation & Environment
  - [ ] 2.1 00.01 How to use this course (learning path Mermaid, time estimates)
  - [ ] 2.2 00.02 Environment setup (Python 3.12, uv, editor, Ollama, model pull, `.env`)
  - [ ] 2.3 00.03 Verifying setup (doctor walkthrough)
  - [ ] 2.4 Module wrap-up; commit `feat(module-00): ...`; push

- [ ] 3. Module 01 — Python for Experienced Developers
  - [ ] 3.1 01.01 Python's mental model
  - [ ] 3.2 01.02 Data structures, comprehensions, iterators, generators
  - [ ] 3.3 01.03 Functions, closures, decorators, context managers
  - [ ] 3.4 01.04 Classes, dataclasses, Protocols, type hints, mypy
  - [ ] 3.5 01.05 Pydantic
  - [ ] 3.6 01.06 Packaging, modules, pyproject, uv, venvs
  - [ ] 3.7 01.07 asyncio and concurrency, the GIL in practice
  - [ ] 3.8 01.08 Testing with pytest
  - [ ] 3.9 01.09 httpx and FastAPI basics
  - [ ] 3.10 01.10 NumPy and pandas essentials
  - [ ] 3.11 Module wrap-up; commit; push

- [ ] 4. Module 02 — AI Foundations
  - [ ] 4.1 02.01 AI vs. ML vs. DL vs. GenAI
  - [ ] 4.2 02.02 How machines learn
  - [ ] 4.3 02.03 First model with scikit-learn
  - [ ] 4.4 02.04 Neuron and tiny network from scratch in NumPy
  - [ ] 4.5 02.05 Same network in PyTorch
  - [ ] 4.6 02.06 Overfitting, splits, metrics
  - [ ] 4.7 Module wrap-up; commit; push

- [ ] 5. Module 03 — Language Models and Transformers
  - [ ] 5.1 03.01 Tokenization (BPE from scratch, tiktoken, HF tokenizers)
  - [ ] 5.2 03.02 Embeddings and cosine similarity
  - [ ] 5.3 03.03 N-grams to neural LMs
  - [ ] 5.4 03.04 Attention from scratch
  - [ ] 5.5 03.05 Transformer architecture end-to-end
  - [ ] 5.6 03.06 Running a small open model with transformers
  - [ ] 5.7 03.07 Sampling
  - [ ] 5.8 03.08 How modern LLMs are trained
  - [ ] 5.9 Module wrap-up; commit; push

- [ ] 6. Module 04 — Working with LLM APIs
  - [ ] 6.1 04.01 Chat completions through one provider abstraction
  - [ ] 6.2 04.02 System prompts, roles, conversation state
  - [ ] 6.3 04.03 Streaming
  - [ ] 6.4 04.04 Structured outputs with retry
  - [ ] 6.5 04.05 Prompt engineering with measured comparisons
  - [ ] 6.6 04.06 Cost, latency, rate limits, retries, caching
  - [ ] 6.7 04.07 Context windows and context management
  - [ ] 6.8 Module wrap-up; commit; push

- [ ] 7. Module 05 — Embeddings and Vector Search
  - [ ] 7.1 05.01 Generating embeddings
  - [ ] 7.2 05.02 Brute-force semantic search
  - [ ] 7.3 05.03 ANN, HNSW, FAISS
  - [ ] 7.4 05.04 Chroma and pgvector (docker-compose)
  - [ ] 7.5 05.05 Hybrid search and RRF
  - [ ] 7.6 Module wrap-up; commit; push

- [ ] 8. Module 06 — RAG
  - [ ] 8.1 06.01 RAG from scratch
  - [ ] 8.2 06.02 Chunking strategies (measured)
  - [ ] 8.3 06.03 Document loading
  - [ ] 8.4 06.04 Re-ranking
  - [ ] 8.5 06.05 Query rewriting, multi-query, HyDE
  - [ ] 8.6 06.06 Citations and grounding
  - [ ] 8.7 06.07 Evaluating RAG
  - [ ] 8.8 06.08 Same pipeline with a framework; comparison
  - [ ] 8.9 Module wrap-up; commit; push

- [ ] 9. Module 07 — Tool Use and Function Calling
  - [ ] 9.1 07.01 Function calling under the hood
  - [ ] 9.2 07.02 Tools with Pydantic schemas
  - [ ] 9.3 07.03 Parallel calls and error feedback
  - [ ] 9.4 07.04 Tool security
  - [ ] 9.5 Module wrap-up; commit; push

- [ ] 10. Module 08 — AI Agents
  - [ ] 10.1 08.01 Workflow vs. agent
  - [ ] 10.2 08.02 ReAct loop from scratch
  - [ ] 10.3 08.03 Memory
  - [ ] 10.4 08.04 Planning and reflection
  - [ ] 10.5 08.05 LangGraph workflows, checkpoints, human-in-the-loop
  - [ ] 10.6 08.06 Agent framework survey (verify each is actively maintained)
  - [ ] 10.7 08.07 Agentic RAG
  - [ ] 10.8 Module wrap-up; commit; push

- [ ] 11. Module 09 — Multi-Agent Systems
  - [ ] 11.1 09.01 Why and when to use multiple agents
  - [ ] 11.2 09.02 Patterns
  - [ ] 11.3 09.03 Supervisor + specialists in LangGraph
  - [ ] 11.4 09.04 Failure modes and mitigations
  - [ ] 11.5 Module wrap-up; commit; push

- [ ] 12. Module 10 — Model Context Protocol
  - [ ] 12.1 10.01 The problem MCP solves; architecture; hand-written message flow
  - [ ] 12.2 10.02 MCP server over SQLite (official SDK, current v2 API)
  - [ ] 12.3 10.03 MCP client driving an LLM
  - [ ] 12.4 10.04 Connecting to real hosts (Claude Desktop, Kiro, VS Code)
  - [ ] 12.5 10.05 MCP security
  - [ ] 12.6 10.06 Remote MCP over Streamable HTTP in Docker
  - [ ] 12.7 Module wrap-up; commit; push

- [ ] 13. Module 11 — Agent-to-Agent Protocol
  - [ ] 13.1 11.01 A2A vs. MCP
  - [ ] 13.2 11.02 Core concepts and task lifecycle
  - [ ] 13.3 11.03 A2A server agent
  - [ ] 13.4 11.04 A2A client agent
  - [ ] 13.5 11.05 Two frameworks collaborating over A2A, one using MCP
  - [ ] 13.6 Module wrap-up; commit; push

- [ ] 14. Module 12 — Evaluation, Observability, Safety
  - [ ] 14.1 12.01 Eval harness with pytest
  - [ ] 14.2 12.02 Tracing (OpenTelemetry + local Langfuse or Phoenix)
  - [ ] 14.3 12.03 Guardrails and prompt-injection demo + mitigation
  - [ ] 14.4 12.04 Hallucination, bias, responsible AI
  - [ ] 14.5 Module wrap-up; commit; push

- [ ] 15. Module 13 — Customizing Models
  - [ ] 15.1 13.01 Prompting vs. RAG vs. fine-tuning
  - [ ] 15.2 13.02 LoRA/QLoRA with PEFT (CPU reduced scale + Colab path)
  - [ ] 15.3 13.03 Quantization, GGUF, Ollama
  - [ ] 15.4 Module wrap-up; commit; push

- [ ] 16. Module 14 — Production GenAI Engineering
  - [ ] 16.1 14.01 FastAPI serving with SSE
  - [ ] 16.2 14.02 Caching, rate limiting, provider fallbacks
  - [ ] 16.3 14.03 Cost tracking and token budgets
  - [ ] 16.4 14.04 Docker and docker-compose
  - [ ] 16.5 14.05 GenAI system design reference architectures
  - [ ] 16.6 Module wrap-up; commit; push

- [ ] 17. Module 15 — Capstone: Enterprise Knowledge Assistant
  - [ ] 17.1 M1 Ingestion, hybrid search, re-ranking
  - [ ] 17.2 M2 RAG answers with citations
  - [ ] 17.3 M3 MCP server
  - [ ] 17.4 M4 LangGraph agent using MCP tools
  - [ ] 17.5 M5 A2A specialist agent
  - [ ] 17.6 M6 FastAPI backend with SSE streaming
  - [ ] 17.7 M7 Guardrails
  - [ ] 17.8 M8 Eval suite
  - [ ] 17.9 M9 Tracing
  - [ ] 17.10 M10 docker-compose deployment
  - [ ] 17.11 Module wrap-up; commit; push

- [ ] 18. Appendices and final checks
  - [ ] 18.1 `docs/glossary.md` (every term links to its introducing lesson)
  - [ ] 18.2 `docs/python-quick-reference.md`
  - [ ] 18.3 `docs/troubleshooting.md`
  - [ ] 18.4 `docs/resources.md` grouped by module
  - [ ] 18.5 `docs/learning-path.md`
  - [ ] 18.6 Full `scripts/check_links.py` run; fix or mark every failure
  - [ ] 18.7 Final commit `docs: appendices, glossary, and link check`; push
  - [ ] 18.8 Final report: modules completed, cloud/GPU lessons, unverified links, version-sensitivity risks
    - _Requirements: 10.1–10.4, 11.6_
