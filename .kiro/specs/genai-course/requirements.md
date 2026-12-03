# Requirements: "GenAI: Zero to Agents" Course Repository

## Introduction

A public GitHub repository that teaches experienced software developers with no AI/ML background
and little Python experience to build GenAI systems in Python: LLM apps, RAG, tool use, agents,
multi-agent systems, MCP servers and clients, and A2A integrations. The course is 16 modules
(00–15) plus appendices. Every lesson is a folder with a README, a runnable `main.py`, exercises,
reference solutions, and offline tests. Everything runs locally for free by default (Ollama),
with optional cloud providers.

Audience, philosophy, stack, layout, and quality rules are defined in the steering files
(`.kiro/steering/product.md`, `tech.md`, `structure.md`, `content-quality.md`). This document
states the testable requirements.

## Glossary

- **Lesson**: one folder under `modules/<NN-module>/<NN-lesson>/`.
- **Lesson files**: `README.md`, `main.py`, `exercises.py`, `solutions/exercises.py`, `test_lesson.py`.
- **Provider**: an implementation of the `LLMProvider` Protocol in `common/llm/`.
- **FakeLLM**: a deterministic Provider used by tests and CI.
- **Offline test run**: `uv run pytest` with no network, no model server, and no API keys.

---

## Requirement 1: Repository foundation

**User story:** As a learner, I want to clone the repo and be running the first lesson in under
five commands, so that setup does not block learning.

1. The repository SHALL contain the files and folders listed in `structure.md`.
2. The repository SHALL be a single uv project targeting Python 3.12 with a committed `uv.lock`.
3. WHEN a learner runs `make setup` THEN only the `core` and `dev` dependency groups SHALL be installed.
4. WHEN a learner runs `make setup MODULE=<NN>` THEN the dependency groups for that module SHALL be installed.
5. The PyTorch package SHALL NOT be installed by any group required for Modules 00 or 01.
6. The Makefile SHALL provide `setup`, `doctor`, `test`, `lint`, `run-lesson LESSON=<path>`, and `clean` targets.
7. `.env.example` SHALL document every optional variable with a comment; no real secrets SHALL be committed; `.env` SHALL be gitignored.
8. The code SHALL be MIT licensed and the README SHALL state the content license.
9. The root README SHALL contain: a one-paragraph pitch, a Mermaid learning-path diagram, a quickstart of five or fewer commands, a module table (number, title, what you build, time, local/cloud/GPU), a CI badge, license, and contribution link.

## Requirement 2: Shared LLM abstraction

**User story:** As a learner, I want one interface for all LLM providers, so that I can switch
between a local model and cloud models without changing lesson code.

1. `common/llm/` SHALL define an `LLMProvider` Protocol supporting chat, streaming, structured (Pydantic-validated) output, and tool calling.
2. `common/llm/` SHALL define an `EmbeddingProvider` Protocol.
3. The system SHALL provide Ollama, OpenAI, Anthropic, and Fake implementations of `LLMProvider`.
4. WHEN no provider is configured THEN `get_provider()` SHALL return the Ollama provider.
5. WHEN `GENAI_PROVIDER` is set in the environment or `.env` THEN `get_provider()` SHALL return that provider.
6. IF the selected provider is unreachable or its key is missing THEN the system SHALL raise a `SetupError` whose message states the cause and the exact fix.
7. FakeLLM SHALL return scripted, deterministic responses, including scripted tool calls and streamed chunks, with no network access.
8. `common/` SHALL pass `mypy --strict` and `ruff check`.

## Requirement 3: Environment doctor

**User story:** As a learner, I want one command that tells me what is wrong with my setup.

1. `scripts/doctor.py` SHALL check: Python version, installed dependency groups, Ollama reachability, presence of the default local model, optional API keys, Docker availability, and GPU/MPS availability.
2. The doctor SHALL print a labeled PASS/WARN/FAIL line per check, with a fix for every non-PASS line.
3. Optional items (cloud keys, Docker, GPU) SHALL report WARN, never FAIL, when missing.
4. The doctor SHALL exit with code 0 when there are no FAIL results and 1 otherwise.
5. The doctor SHALL never print the value of an API key.

## Requirement 4: Lesson structure and content

**User story:** As a learner, I want every lesson to follow the same shape, so that I always know where to find the explanation, the code, and the exercises.

1. Every lesson folder SHALL contain the five lesson files (Module 00.01 and conceptual lessons may have a minimal `main.py`, but SHALL still contain all five files).
2. Every lesson README SHALL contain every heading of the template in `structure.md`, in order.
3. Every lesson README SHALL begin with a prerequisites line linking only to earlier lessons, a time estimate, a Requires value (local, cloud, or GPU), and a Library versions line.
4. Every concept SHALL be presented as plain-English analogy, then real-world example, then technical deep dive.
5. Lessons covering the core ideas (neuron, attention, embedding similarity, RAG pipeline, ReAct loop, tool calling, MCP message flow) SHALL implement a minimal version by hand before using a library.
6. Each module SHALL include an Industry Reality Check separating established practice, emerging practice, and hype.
7. No file in the repository SHALL name or show code from a programming language other than Python.
8. Lesson code SHALL use realistic data and SHALL NOT use placeholder names such as `foo` or `bar`.
9. Each lesson SHALL provide 3–5 Experiment prompts and exercises graded easy to hard.

## Requirement 5: Runnable code

**User story:** As a learner, I want every example to run exactly as documented.

1. Every `main.py` SHALL run with `uv run python modules/<module>/<lesson>/main.py` and with `make run-lesson LESSON=<module>/<lesson>`.
2. Every `main.py` SHALL have a module docstring stating what it demonstrates and the command to run it.
3. Every `main.py` SHALL print labeled, step-by-step output.
4. IF a required model, key, service, or dependency group is missing THEN `main.py` SHALL print a one-paragraph explanation and fix and exit with a non-zero code, without a stack trace.
5. The "Run It" section of each README SHALL show output captured from a real run.
6. WHEN a lesson genuinely requires a cloud model or GPU THEN its README header SHALL say so and explain why.

## Requirement 6: Tests and CI

**User story:** As a maintainer, I want every lesson tested without models or keys, so that CI catches regressions.

1. Every `test_lesson.py` SHALL pass in an offline test run.
2. Tests requiring a network, model, Docker, or GPU SHALL be marked (`integration`, `docker`, `gpu`) and skipped by default.
3. Every exercise SHALL have a reference solution that passes its tests.
4. Learners SHALL be able to run the same tests against their own `exercises.py`.
5. CI SHALL run `ruff check`, `ruff format --check`, `mypy common/`, structure check, language check, and the offline test run on every push and pull request.

## Requirement 7: Curriculum coverage

**User story:** As a learner, I want the full path from Python basics to A2A.

1. The repository SHALL contain Modules 00–15 with every lesson listed in the course spec (Section 3), with titles allowed to change but no topic dropped.
2. Module 04 lessons SHALL use the `common/llm/` abstraction for all model calls.
3. Module 06 SHALL include a hand-built RAG pipeline and the same pipeline in a framework, with a measured comparison on a golden Q&A set (retrieval recall, MRR, faithfulness).
4. Module 08.06 SHALL include only frameworks with a release within roughly six months of writing, and a comparison table on abstraction level, control, and production readiness.
5. Module 10 SHALL include an MCP server over SQLite, an MCP client used by an LLM, host config examples, a security lesson, and a Dockerized remote server over Streamable HTTP.
6. Module 11 SHALL include an A2A server, an A2A client, and two agents built with different frameworks collaborating over A2A, one of which uses an MCP server for its tools.
7. Module 12.03 SHALL include a working prompt-injection attack demo and its mitigation.
8. Module 13.02 SHALL run on a free Colab GPU or on CPU at reduced scale, and SHALL document hardware needs.
9. Module 15 SHALL deliver the Enterprise Knowledge Assistant as milestones that each run on their own.

## Requirement 8: Version currency

**User story:** As a learner, I want code that works with today's libraries.

1. Before implementing code against a fast-moving library, the current stable version and API SHALL be checked.
2. Every lesson README SHALL record the library versions used.
3. WHEN current documentation conflicts with the course spec THEN the lesson SHALL follow the documentation and note the deviation.

## Requirement 9: References

**User story:** As a learner, I want trustworthy follow-up material.

1. Every lesson SHALL have 2–5 Go Deeper resources, each with a type label, difficulty, and one-sentence reason.
2. Every URL SHALL have been fetched and confirmed, or the resource SHALL be listed by title and author with `(link unverified)`.
3. `scripts/check_links.py` SHALL check every external link in every Markdown file and report each broken link with file and line, exiting non-zero if any are broken.

## Requirement 10: Appendices

1. `docs/glossary.md` SHALL list every AI term alphabetically, each linking to the lesson that introduces it.
2. `docs/python-quick-reference.md` SHALL cover the syntax, idioms, and libraries used in the course.
3. `docs/troubleshooting.md` SHALL cover Ollama, CUDA/MPS, dependency conflicts, and API errors.
4. `docs/resources.md` SHALL list curated resources grouped by module.

## Requirement 11: Git and delivery

1. The repository SHALL use `main` as the default branch and Conventional Commits.
2. There SHALL be at least one commit per completed module.
3. Pushes SHALL happen after each module once local lint, type, and test checks pass. Force-pushing to `main` SHALL NOT happen.
4. Creating the GitHub repository SHALL require the owner's explicit approval.
5. The GitHub repository SHALL have a description and the topics: generative-ai, llm, rag, agents, mcp, a2a, python, langgraph, vector-search, course.
6. At the end, a final report SHALL list modules completed, lessons needing cloud/GPU, unverified links, and version-sensitivity risks.
