---
inclusion: always
---

# Tech Stack and Coding Standards

## Runtime and tooling

- Python **3.12** (pinned in `.python-version`). `requires-python = ">=3.12,<3.13"`.
- Package management: **uv**. One uv project at the repo root. `uv.lock` is committed.
- Dependencies are declared with a lower bound and a next-major cap in `pyproject.toml`; `uv.lock`
  pins every exact version. They are split into **dependency groups** so a learner only downloads
  what the current module needs. A Module 01 learner must never download PyTorch.
- Core packages (pydantic, pydantic-settings, httpx, python-dotenv) are `[project].dependencies`,
  installed by plain `uv sync`. Groups are added to `pyproject.toml` when their module is built.
- Read exact versions for README "Library versions" lines from `uv.lock`.
- Lint and format: `ruff check` and `ruff format`. Type checking: `mypy` (strict on `common/`).
- Tests: `pytest`. CI: GitHub Actions running ruff, mypy, and pytest on every push and PR.
- Docker / docker-compose only where needed: pgvector, observability, remote MCP, capstone.

## Dependency groups (pyproject.toml `[dependency-groups]`)

| Group        | Used by modules | Main contents |
|--------------|-----------------|---------------|
| `dev`        | all             | ruff, mypy, pytest, pytest-asyncio, respx |
| `core`       | 00, 01, 04+     | pydantic, pydantic-settings, httpx, python-dotenv, rich |
| `python`     | 01              | fastapi, uvicorn, numpy, pandas |
| `ml`         | 02              | numpy, pandas, scikit-learn, matplotlib, torch (CPU) |
| `nlp`        | 03, 05          | tiktoken, tokenizers, transformers, sentence-transformers |
| `llm`        | 04+             | ollama, openai, anthropic, tenacity |
| `vector`     | 05, 06          | faiss-cpu, chromadb, psycopg, pgvector, rank-bm25 |
| `rag`        | 06              | pypdf, beautifulsoup4, markdown-it-py, llama-index-core (or langchain) |
| `agents`     | 07–09           | langgraph, langchain-core, framework survey extras |
| `mcp`        | 10              | mcp |
| `a2a`        | 11              | a2a-sdk |
| `ops`        | 12, 14          | opentelemetry-sdk, langfuse or arize-phoenix, sse-starlette |
| `finetune`   | 13              | peft, trl, accelerate, datasets (bitsandbytes documented as GPU-only) |

`make setup MODULE=05` (or `uv sync --inexact --group <name>`) installs what that module needs
without removing earlier groups.

## Version policy

- Before writing code against a fast-moving library (LangChain, LangGraph, LlamaIndex, OpenAI SDK,
  Anthropic SDK, MCP Python SDK, A2A Python SDK, agent frameworks), check the current stable
  version and its current API. Do not write code from memory of an old API.
- Record the exact versions used in the `> Library versions:` line at the top of every lesson README.
- If the current documentation conflicts with the course spec, follow the documentation and note
  the deviation in the lesson README under "How It Actually Works".

### Known version-sensitive points (snapshot, December 2026; re-verify at implementation time)

- **MCP Python SDK** (`mcp`): v2.x is the stable line and implements the 2026-07-28 MCP spec,
  which is stateless (no initialize handshake, no session id, no server-initiated requests).
  Reports indicate v2 renamed the `FastMCP` class to `MCPServer`. Module 10 must be written
  against v2 and explain the deviation from the "FastMCP" wording in the course spec.
- **A2A Python SDK** (`a2a-sdk`): v1.x implements A2A spec 1.0 (proto-based types, compatibility
  mode for 0.3). Older tutorials target 0.3; do not copy them.
- **LangGraph**: 1.2.x line.
- Framework survey (08.06): confirm each framework had a release in the last ~6 months before
  including it.

## LLM provider abstraction (`common/llm/`)

- `LLMProvider` is a `typing.Protocol` with `chat()`, `stream()`, and `chat_structured()`
  (plus `embed()` on a separate `EmbeddingProvider` Protocol).
- Implementations: `OllamaProvider` (default), `OpenAIProvider`, `AnthropicProvider`, `FakeLLM`.
- `get_provider()` reads `common/config.py` settings (pydantic-settings, `.env`) and returns the
  configured provider. Lessons depend on the Protocol, never on a concrete class (dependency injection).
- `FakeLLM` returns deterministic, scripted responses (including scripted tool calls) so tests and
  CI run with no network, no model, and no keys.
- Default local model: a small Ollama model (e.g. `llama3.2:3b` or `qwen2.5:3b`, whichever is
  current and supports tool calling); configurable via `GENAI_OLLAMA_MODEL`.

## Coding standards

- Type hints on every function signature. `from __future__ import annotations` is not required
  on 3.12; use built-in generics (`list[str]`, `dict[str, int]`, `X | None`).
- Prefer `dataclasses` / Pydantic models over loose dicts at boundaries.
- No bare `except:`. Catch specific exceptions; convert provider/network failures into a
  `common.errors.SetupError` with a human-readable fix, printed without a stack trace.
- No global mutable state except module-level constants.
- No `foo`/`bar` toy code. Use realistic data (support tickets, product docs, HR policies, invoices).
- Secrets only from environment / `.env` (gitignored). Never log keys.

## Every `main.py` must

- Run with `uv run python modules/<module>/<lesson>/main.py` and via `make run-lesson LESSON=<module>/<lesson>`.
- Start with a module docstring stating what it demonstrates and the exact command to run it.
- Print clear, labeled, step-by-step output (use `common.utils.step()` / `rich`).
- Handle a missing model, missing package group, or missing key with a helpful message, not a stack trace.
- Be heavily commented where the concept lives, lightly commented elsewhere.
- Contain a `main()` function guarded by `if __name__ == "__main__":` so tests can import it.

## Every `test_lesson.py` must

- Run offline with `FakeLLM` (no network, no model, no keys). Network-dependent tests are marked
  `@pytest.mark.integration` and skipped by default.
- Smoke-test `main()` (or its core functions) and check exercise solutions.
- Exercises are tested by importing from `solutions/`; the same tests can be pointed at
  `exercises.py` via `pytest --target=exercises` so learners can check their own work.
