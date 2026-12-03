# Design: "GenAI: Zero to Agents"

This document describes how the repository is built: shared infrastructure, test strategy,
tooling, datasets, the per-module technical plan, and known risks. Audience, stack, layout,
and writing rules live in `.kiro/steering/` and are not repeated here.

## 1. Architecture overview

```mermaid
flowchart LR
    subgraph Learner
        L[Lesson main.py]
        T[test_lesson.py]
    end
    subgraph common
        F[factory.get_provider]
        P[[LLMProvider Protocol]]
        E[[EmbeddingProvider Protocol]]
        O[OllamaProvider]
        OA[OpenAIProvider]
        AN[AnthropicProvider]
        FK[FakeLLM / FakeEmbedder]
        S[structured.generate_structured]
        C[config.Settings]
        ER[errors.SetupError]
    end
    L --> F --> C
    F --> P
    P -.implemented by.-> O & OA & AN & FK
    L --> S --> P
    T --> FK
    O --> OL[(Ollama :11434)]
    OA --> OAPI[(OpenAI API)]
    AN --> AAPI[(Anthropic API)]
```

*What to notice:* lessons depend only on the Protocol and the factory. Tests inject FakeLLM directly,
so no lesson test touches the network.

## 2. `common/` package

### 2.1 `common/llm/base.py` — types and Protocols

```python
Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]  # already JSON-decoded; validation is the caller's job


class Message(BaseModel):
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = []
    tool_call_id: str | None = None  # set when role == "tool"


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (usually from a Pydantic model)


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class ChatResponse(BaseModel):
    content: str
    tool_calls: list[ToolCall]
    usage: Usage | None
    model: str
    latency_ms: float


class LLMProvider(Protocol):
    name: str
    model: str

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResponse: ...
    def stream(self, messages: Sequence[Message], **kwargs: Any) -> Iterator[str]: ...
    async def achat(self, messages: Sequence[Message], **kwargs: Any) -> ChatResponse: ...
    def astream(self, messages: Sequence[Message], **kwargs: Any) -> AsyncIterator[str]: ...


class EmbeddingProvider(Protocol):
    name: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
```

Design decisions:

- **Pydantic types, not provider SDK types.** Each provider translates to and from its SDK.
  This is the adapter pattern; Module 04.01 teaches it explicitly.
- **Structured output is a helper, not a Protocol method.** `generate_structured(provider,
  messages, schema: type[T], max_retries=2) -> T` asks for JSON, validates with Pydantic, and on
  `ValidationError` appends the error text to the conversation and retries. One implementation
  works for every provider. Native structured-output features (provider JSON schema modes) are
  shown in 04.04 as an optimization.
- **Lazy SDK imports.** `openai`, `anthropic`, and `ollama` are imported inside the provider
  constructor. A missing package raises `SetupError("Install with: uv sync --group llm")`.
- **Async methods** exist from the start because Modules 01.07, 14, and 15 need them.

### 2.2 Providers

| Class | Backend | Notes |
|---|---|---|
| `OllamaProvider` | `ollama` SDK → `http://localhost:11434` | Default. Health check `GET /api/tags`; model-missing error suggests `ollama pull <model>`. |
| `OpenAIProvider` | `openai` SDK | Needs `OPENAI_API_KEY`. |
| `AnthropicProvider` | `anthropic` SDK | Needs `ANTHROPIC_API_KEY`. System prompt is moved to the top-level `system` parameter; tool results mapped to content blocks. |
| `FakeLLM` | none | Constructed with a script: a list of `ChatResponse`s, or a `Callable[[list[Message]], ChatResponse]` for rule-based replies. Records every call in `.calls` for assertions. Streams by splitting content into word chunks. |
| `FakeEmbedder` | none | Deterministic hashed bag-of-words vectors (fixed dimension, L2-normalized). Similar texts get similar vectors, so retrieval tests are meaningful. |
| `SentenceTransformerEmbedder` | `sentence-transformers` | Default local embedder for Modules 05+. |
| `OllamaEmbedder` | Ollama `/api/embed` | Optional. |

`factory.get_provider(name: str | None = None) -> LLMProvider` and `get_embedder(...)`.
`common/llm/__init__.py` re-exports the public API.

### 2.3 `common/config.py`

`Settings(BaseSettings)` with `env_prefix="GENAI_"`, reading `.env`:
`provider` (`ollama|openai|anthropic|fake`, default `ollama`), `ollama_host`, `ollama_model`,
`openai_model`, `anthropic_model`, `embedding_model`, `request_timeout_s`, `cache_dir`.
API keys use the providers' standard names (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) as `SecretStr`.
`get_settings()` is cached with `functools.lru_cache`.

### 2.4 `common/errors.py` and `common/utils.py`

- `SetupError(Exception)` with `problem` and `fix` fields.
- `run_main(main: Callable[[], None])`: calls `main()`, catches `SetupError` and prints a
  two-line friendly message to stderr, exit code 2. Every `main.py` ends with
  `if __name__ == "__main__": run_main(main)`.
- `require(module_name, group)`: imports an optional dependency or raises `SetupError` naming the uv group.
- `step(n, title)`, `show(label, value)`, `timer()` output helpers (`rich` with plain-text fallback
  when output is not a TTY, so captured "Run It" samples stay readable).

## 3. Testing design

- Root `conftest.py`:
  - `--target={solutions,exercises}` option (default `solutions`).
  - `lesson_file(name)` fixture: loads a sibling file of the requesting test by path using
    `importlib.util.spec_from_file_location`, registering it under a unique module name.
  - `exercise_module` fixture: loads `solutions/exercises.py` or `exercises.py` based on `--target`.
  - `fake_llm` and `fake_embedder` fixtures.
  - Markers `integration`, `docker`, `gpu`, `slow`; skipped unless `--run-integration` etc. is passed.
- `pyproject.toml`: `[tool.pytest.ini_options] addopts = "--import-mode=importlib"`,
  `testpaths = ["common", "modules", "scripts"]`.
- **Lazy-dependency rule for tests:** a lesson test whose dependency group is not installed is
  skipped with `pytest.importorskip`, so `make test` works for a learner who has only installed
  early groups. CI installs all CPU groups and runs everything not marked `gpu/docker/integration`.
- Exercise stubs raise `NotImplementedError("TODO: ...")`; a learner running
  `pytest --target=exercises` sees which exercises remain.

## 4. Tooling

| Script / file | Purpose |
|---|---|
| `scripts/doctor.py` | Checks in Requirement 3. Uses only the stdlib plus `httpx` if present, so it works before groups are installed. Each check is a function returning `CheckResult(name, status, detail, fix)`. |
| `scripts/check_links.py` | Extracts `[text](http...)` and bare URLs from all Markdown; HEAD then GET fallback with `httpx`, concurrency limit 8, retries 2; treats 2xx/3xx as OK; prints `file:line url status`; exits 1 on any failure. `--offline` mode only validates relative links and anchors. |
| `scripts/check_structure.py` | Verifies lesson files and README headings in template order, prerequisites link backwards only (by comparing lesson IDs). |
| `scripts/check_language_mentions.py` | Deny-list scan of all tracked text files for names of other programming languages (word-boundary, case-insensitive, with a small allow-list for unavoidable tokens such as file extensions in tooling configs). |
| `Makefile` | `setup [MODULE=NN]`, `doctor`, `test`, `lint` (ruff + format check + mypy + structure + language), `run-lesson LESSON=06-rag/01-rag-from-scratch`, `links`, `clean`. |
| `.github/workflows/ci.yml` | `astral-sh/setup-uv`, Python 3.12, `uv sync --all-groups` excluding `finetune` GPU extras, CPU-only torch index, then `make lint` and `make test`. Model weights are not downloaded in CI; tests needing them are marked `integration`. |

PyTorch CPU wheels: configure a uv index `pytorch-cpu` (`https://download.pytorch.org/whl/cpu`)
with `explicit = true` and `[tool.uv.sources] torch = { index = "pytorch-cpu" }` for Linux so CI
and laptops avoid the multi-GB CUDA build. Learners with GPUs follow `docs/troubleshooting.md`.

## 5. Data (`data/`)

All bundled data is either original (written for this course, CC BY 4.0) or from a source whose
license allows redistribution; `data/LICENSES.md` records the source and license of each file.

| Path | Content | Used in |
|---|---|---|
| `data/company-docs/` | ~30 original Markdown, HTML, and PDF documents for a fictional company "Harbor & Pine Outfitters": HR policies, IT runbooks, product specs, travel/expense policy, security policy. Deliberately contains overlapping and conflicting facts, tables, and long sections to make chunking and re-ranking measurable. | 05, 06, 08.07, 12, 15 |
| `data/company-docs/golden_qa.jsonl` | ~40 question/answer/source-doc triples written by hand | 06.07, 12.01, 15 |
| `data/support-tickets.csv` | ~500 synthetic, generated-by-script support tickets (category, priority, text) | 01.10, 02.03, 04.05 |
| `data/inventory.sqlite` (built by `scripts/build_sample_db.py`) | Orders, products, customers for the fictional company | 10, 11, 15 |
| scikit-learn bundled datasets | breast cancer (classification), diabetes (regression) — ship with the library, no download | 02 |
| `data/tiny-corpus.txt` | Short public-domain text for n-gram and tokenizer demos (Project Gutenberg, license header retained) | 03 |
| `data/finetune/` | ~300 original instruction pairs in the company's support tone | 13.02 |

Model weights are downloaded on first use (Hugging Face cache / Ollama), never committed.
Default local models: chat — a ~3B Ollama model with tool-calling support; embeddings —
`sentence-transformers/all-MiniLM-L6-v2`; cross-encoder — `cross-encoder/ms-marco-MiniLM-L-6-v2`;
local HF generation (03.06) and fine-tuning (13.02) — a model in the 135M–0.5B range
(e.g. SmolLM2 or Qwen2.5-0.5B-Instruct). Exact model tags are confirmed at implementation time.

## 6. Per-module technical plan

Each row states what `main.py` builds and the from-scratch → library progression.
"FakeLLM" means the offline test strategy for LLM-dependent lessons.

### Module 00 — Orientation
- 00.01: course map, Mermaid learning path, time per module; `main.py` prints the lesson index by
  reading `modules/` (proves the repo layout), test checks it finds all modules.
- 00.02: setup guide for macOS/Linux/Windows (uv, Python 3.12, editor, Ollama, `ollama pull`,
  `.env`). `main.py` prints detected platform and the exact next commands.
- 00.03: `main.py` runs `scripts/doctor.py` checks programmatically and explains each result.

### Module 01 — Python for Experienced Developers
Realistic domain throughout: processing support tickets and invoices.
- 01.01 mental model (names vs. objects, mutability, identity, truthiness, REPL, `dir`/`help`).
- 01.02 lists/dicts/sets/tuples, comprehensions, iterator protocol, generators for streaming a large CSV.
- 01.03 first-class functions, closures, decorators (a `@retry` and `@timed` used later in 04.06), context managers (`with`, `contextlib`).
- 01.04 classes, dataclasses, `Protocol` (structural interfaces — the basis of `common/llm`), type hints, `mypy`.
- 01.05 Pydantic models, validators, `model_json_schema()` (bridge to tool schemas and structured output).
- 01.06 modules/packages, `pyproject.toml`, `uv`, venvs, dependency groups — explains this repo's own layout.
- 01.07 threads vs. processes vs. asyncio, the GIL in practice (CPU-bound vs. I/O-bound timing table), `asyncio.gather`, `TaskGroup`, semaphores for rate limiting.
- 01.08 pytest fixtures, parametrize, `monkeypatch`, `unittest.mock`, testing async code.
- 01.09 `httpx` sync/async, timeouts, retries; a tiny FastAPI service with Pydantic models, tested with `TestClient`.
- 01.10 NumPy arrays, broadcasting, vectorization vs. loops (timed), pandas load/filter/group on support tickets.

### Module 02 — AI Foundations
- 02.01 taxonomy diagram; `main.py` contrasts a hand-written rule vs. a learned rule on ticket triage.
- 02.02 data/features/labels/loss; gradient descent on a 1-D line fit, printing loss per step.
- 02.03 scikit-learn linear regression (diabetes) and logistic regression (breast cancer), pipeline + scaler.
- 02.04 neuron and 2-layer MLP in NumPy: forward pass, cross-entropy, manual backprop, training loop; gradient check vs. finite differences.
- 02.05 the same MLP in PyTorch; `autograd` matches the hand gradients (asserted in tests).
- 02.06 splits, cross-validation, overfitting curve (train vs. val), precision/recall/F1/ROC-AUC, confusion matrix.

### Module 03 — Language Models and Transformers
- 03.01 BPE trained from scratch on `tiny-corpus.txt` (~80 lines), then `tiktoken` and HF tokenizers; token-count → cost table.
- 03.02 embeddings: cosine similarity from scratch, then sentence-transformers; nearest-neighbor words/sentences.
- 03.03 bigram/trigram counts model → sampling text; perplexity; why neural models generalize.
- 03.04 scaled dot-product attention in NumPy, causal mask, multi-head split/concat; tests check shapes and softmax rows sum to 1.
- 03.05 a ~150-line decoder-only Transformer block in PyTorch (sinusoidal positions, residuals, layer norm); forward pass shapes; encoder vs. decoder diagram.
- 03.06 HF `transformers` pipeline + manual `generate()` with a small model on CPU (marked `integration` in tests; unit tests use a randomly initialized tiny config).
- 03.07 temperature / top-k / top-p implemented in NumPy on a fixed logits vector, then with the model; seed and determinism.
- 03.08 conceptual: pretraining, SFT, RLHF/RLAIF/DPO, reasoning models; `main.py` computes a toy DPO-style preference loss to make the idea concrete.

### Module 04 — Working with LLM APIs
All calls go through `common/llm`.
- 04.01 raw HTTP call to Ollama with `httpx` first, then the Protocol and three providers; swap via `GENAI_PROVIDER`.
- 04.02 roles, system prompts, a `Conversation` class managing history.
- 04.03 streaming (sync and async), time-to-first-token measurement.
- 04.04 JSON mode, Pydantic-validated extraction (invoice fields), retry-on-validation-failure, native schema modes.
- 04.05 zero/few-shot, CoT, decomposition, templates; measured accuracy on 50 labeled support tickets (before/after table).
- 04.06 token cost estimation, latency percentiles, `tenacity` exponential backoff with jitter, a disk cache keyed by request hash.
- 04.07 context windows: truncation, sliding window, summarization of old turns; token budget accounting.

### Module 05 — Embeddings and Vector Search
- 05.01 sentence-transformers embeddings, batching, normalization; optional API embeddings.
- 05.02 brute-force search with NumPy matrix multiply; top-k; complexity.
- 05.03 ANN: HNSW intuition diagram; FAISS `IndexFlatIP` vs. `IndexHNSWFlat` recall/latency table on ~10k synthetic vectors.
- 05.04 Chroma (local, persistent) and pgvector via `docker compose` (`modules/05-.../04-vector-databases/docker-compose.yml`); trade-off table. pgvector part marked `docker`.
- 05.05 BM25 from scratch, then `rank-bm25`; reciprocal rank fusion implemented by hand; measured gains on golden set.

### Module 06 — RAG
- 06.01 hand-built pipeline over `company-docs` (load → chunk → embed → in-memory store → retrieve → prompt → generate with citations).
- 06.02 fixed-size, sentence, recursive, and heading-aware chunking; recall@k and MRR table per strategy.
- 06.03 loaders: `pypdf`, BeautifulSoup, Markdown; metadata preservation.
- 06.04 cross-encoder re-ranking; before/after metrics.
- 06.05 query rewriting, multi-query, HyDE; measured effect and extra cost.
- 06.06 citation formatting, "answer only from context" prompts, refusal when context is insufficient.
- 06.07 eval: golden set → recall@k, MRR, LLM-as-judge faithfulness, with limitations (judge bias, position bias, self-preference) and a human spot-check.
- 06.08 same pipeline in LlamaIndex **or** LangChain (pick the one with the more stable current API at implementation time); side-by-side metrics and lines-of-code comparison.

### Module 07 — Tool Use and Function Calling
- 07.01 from scratch: describe tools in the prompt, parse a JSON tool call from text, execute, return; then native tool calling via the Protocol.
- 07.02 `@tool` decorator in `common/tools.py` generating `ToolSpec` from a Pydantic model / type hints; argument validation.
- 07.03 parallel tool calls (`asyncio.gather`), timeouts, errors returned to the model as tool messages.
- 07.04 security: allow-lists, path traversal and SQL injection via model arguments (demo + fix), read-only DB user, subprocess sandboxing limits.

### Module 08 — AI Agents
- 08.01 workflow vs. agent; same task as a fixed chain and as an agent, comparing steps/tokens/reliability.
- 08.02 ReAct loop from scratch with max-step and repeated-action guards; trace printed per step.
- 08.03 conversation buffer, summarizing memory, vector long-term memory.
- 08.04 plan-and-execute and reflection loops; measured quality vs. cost.
- 08.05 LangGraph: `StateGraph`, nodes, conditional edges, `MemorySaver`-style checkpointer, `interrupt` for human approval.
- 08.06 survey: OpenAI Agents SDK, Google ADK, CrewAI, Pydantic AI (and others if relevant), each verified active; same tiny task in each where runnable locally; comparison table.
- 08.07 agentic RAG: retrieval as a tool, the agent decides whether/what to retrieve, with grading of retrieved chunks.

### Module 09 — Multi-Agent Systems
- 09.01 cost model (latency, tokens, debugging) with measured single- vs. multi-agent numbers.
- 09.02 patterns implemented minimally in plain Python: supervisor, handoff, router, debate.
- 09.03 LangGraph supervisor + specialists (policy researcher, data analyst over SQLite, writer).
- 09.04 failure injection: infinite delegation loops, error amplification, cost explosion; mitigations (step budgets, token budgets, circuit breakers).

### Module 10 — MCP
- 10.01 N×M problem, host/client/server, transports, primitives; hand-written JSON-RPC exchange printed message by message.
- 10.02 server with the official SDK over `data/inventory.sqlite`: tools (query orders, product lookup), resources (schema, policy docs), a prompt.
- 10.03 client: list tools, convert MCP tool schemas to `ToolSpec`, let the LLM call them (stdio transport).
- 10.04 host config for Claude Desktop, Kiro, and VS Code (JSON snippets), plus MCP Inspector usage.
- 10.05 security: tool poisoning demo (malicious tool description), injection via tool output, auth for HTTP servers, least privilege.
- 10.06 Streamable HTTP server in Docker; client connects remotely. Marked `docker`.

**Version note:** the current SDK (v2, implementing the stateless 2026-07-28 spec) reportedly
renames `FastMCP` to `MCPServer`. The lesson will follow the current SDK and explain the rename.

### Module 11 — A2A
- 11.01 A2A vs. MCP diagram and decision table.
- 11.02 Agent Card, discovery (`/.well-known/agent-card.json` or the path the current spec defines), task lifecycle state diagram, messages, artifacts, streaming, push notifications; hand-written request/response walk-through.
- 11.03 A2A server agent (HR policy agent) with `a2a-sdk` 1.x.
- 11.04 A2A client agent that fetches the card, sends a task, streams updates.
- 11.05 LangGraph agent (uses the Module 10 MCP server for tools) delegating over A2A to an agent built with a different framework (e.g. Google ADK or Pydantic AI, whichever has current A2A support).

### Module 12 — Evaluation, Observability, Safety
- 12.01 pytest eval harness: datasets, scorers (exact, contains, LLM-judge), thresholds, regression reports.
- 12.02 OpenTelemetry spans around LLM/tool calls; Langfuse **or** Arize Phoenix via Docker (pick the simpler current local setup).
- 12.03 guardrails: input/output validation, PII redaction (regex + optional Presidio), indirect prompt injection attack through a poisoned document, then layered mitigations, measured attack success rate before/after.
- 12.04 hallucination types, bias probes, responsible AI checklist.

### Module 13 — Customizing Models
- 13.01 decision framework (prompting vs. RAG vs. fine-tuning) as a flowchart and cost table.
- 13.02 LoRA with PEFT (+ TRL `SFTTrainer`) on a ~0.5B model; CPU reduced-scale path (few steps, tiny subset) and a Colab GPU notebook path with QLoRA; hardware table. Tests use a tiny random model. Marked `gpu` for the full run.
- 13.03 quantization: int8/int4 math explained, size/latency comparison, GGUF and Ollama `Modelfile`.

### Module 14 — Production GenAI Engineering
- 14.01 FastAPI app: async endpoints, SSE streaming, request validation, dependency-injected provider.
- 14.02 exact cache, semantic cache (embedding similarity threshold), token-bucket rate limiter, provider fallback chain.
- 14.03 per-request cost tracking, budgets per user, middleware that records usage.
- 14.04 Dockerfile (multi-stage, uv) and docker-compose (app + vector DB + observability).
- 14.05 reference architectures (enterprise RAG assistant, agent platform) in Mermaid, with scaling/latency/cost trade-offs.

### Module 15 — Capstone: Enterprise Knowledge Assistant

```mermaid
flowchart TB
    U[User / curl / browser] -->|SSE| API[FastAPI backend]
    API --> G[Guardrails: input]
    G --> AG[LangGraph assistant agent]
    AG -->|MCP tools| MCP[MCP server: inventory + docs search]
    MCP --> DB[(SQLite)]
    MCP --> VS[(Vector store + BM25)]
    VS --> RR[Cross-encoder re-ranker]
    AG -->|A2A| HR[HR policy specialist agent]
    AG --> GO[Guardrails: output]
    API --> OT[OpenTelemetry → tracing UI]
    EV[Eval suite] --> API
```

*What to notice:* every capability from Modules 05–14 appears once, behind a clear boundary.

Milestones, each runnable alone: M1 ingestion + hybrid search + re-rank; M2 RAG answer with
citations; M3 MCP server; M4 LangGraph agent using MCP; M5 A2A specialist; M6 FastAPI + SSE;
M7 guardrails; M8 evals; M9 tracing; M10 docker-compose. Code under `modules/15-capstone/app/`
with milestone guides `modules/15-capstone/NN-milestone-*/README.md`.

## 7. Error handling strategy

| Situation | Behavior |
|---|---|
| Ollama not running | `SetupError`: "Ollama is not reachable at http://localhost:11434." Fix: "Start it with `ollama serve` (or open the Ollama app), then run `make doctor`." |
| Model not pulled | Fix: `ollama pull <model>` |
| Missing dependency group | Fix: `uv sync --group <group>` |
| Missing API key for chosen provider | Fix: add the key to `.env` or set `GENAI_PROVIDER=ollama` |
| Docker service down (pgvector, tracing) | Fix: `docker compose -f <path> up -d` |
| Model returns invalid JSON / invalid tool args | Retried with the validation error fed back (bounded), then a typed exception the lesson handles |

## 8. Environment constraints and verification plan

The build sandbox has **no access to PyPI, Hugging Face, or Ollama downloads** (network mode:
integrations only). It can reach GitHub (git push and the REST API, including Actions job logs).
Verification therefore runs on **GitHub Actions**, which has full internet access:

| Need | Where it runs |
|---|---|
| `uv.lock` | CI `lockfile` job runs `uv lock` on feature branches and commits the result |
| Lint, mypy, structure, language checks | CI `lint` job (ruff and stdlib-only checks also run in the sandbox) |
| Offline tests | CI `test` job (`uv sync --all-groups`, `uv run pytest`) |
| Executing every `main.py` | CI `lessons` job (`scripts/run_lessons.py`); its log is read back with `gh api .../actions/jobs/<id>/logs` and pasted into "Run It" |
| Model-backed lessons (Module 04 on) | CI `lessons` job installs Ollama and pulls `qwen2.5:1.5b` (smaller than the 3B course default so every lesson finishes on a 4-core runner); READMEs say which model produced each sample |
| External links | CI `links` job (`scripts/check_links.py`); non-blocking, plus a weekly schedule |

A lesson task is checked off only after all of these are green for the commit that adds it.

**Deviations from the original plan (recorded here so the spec stays accurate):**

- Version pinning: `pyproject.toml` uses lower bounds with a major-version cap; `uv.lock` holds
  the exact pins. Exact `==` pins in `pyproject.toml` would have to be guessed without PyPI access.
- Dependency groups are added to `pyproject.toml` when the module that needs them is built,
  not all up front, so each lock change is small and reviewable.
- Sample data (`data/`) is created with the first module that uses it, not in the skeleton task.
- Provider modules are named `ollama_provider.py`, `openai_provider.py`, `anthropic_provider.py`
  to avoid confusion with the SDK package names.
- Output helpers print plain text (no `rich`), so CI logs and README samples match exactly.
- `ruff format` also formats Python code blocks inside Markdown files.
- The repository default branch is `spec` because it was the first branch pushed; changing it
  to `main` needs the owner (Settings → General → Default branch). The token used here cannot.

## 9. Risks

| Risk | Mitigation |
|---|---|
| Fast-moving APIs (MCP SDK v2, A2A SDK 1.x, LangGraph, agent frameworks) break lessons | Lockfile pins; version line in every README; integration tests to run on upgrade; final report lists sensitive lessons. |
| Small local models are weak at tool calling and JSON | Pick a model with native tool support; bounded retries; README states expected failure rate; cloud switch documented. |
| Torch/CUDA install size and platform issues | CPU index by default; troubleshooting page; Module 02/03 groups isolated. |
| Non-determinism makes "expected output" drift | Fixed seeds and `temperature=0` where possible; README says which lines vary. |
| Link rot | `check_links.py` in a scheduled (weekly) CI job, not on every push, to avoid flaky builds. |
| Repo size | No model weights or large datasets committed; data folder kept under ~5 MB. |
