# Module 01 — Python for Experienced Developers

Python for people who already know how to program: the object model, the idioms, and the
libraries every later module uses. Each lesson works with the same realistic data, 500 support
tickets from a fictional outdoor-gear retailer (`data/support_tickets.csv`).

**Time:** about 10 hours · **Runs on:** local · **Install:** `make setup MODULE=01` (or `uv sync --inexact --group python`)

## Learning objectives

By the end of this module you will be able to:

- Predict Python's reference and mutation behavior, and avoid its classic traps.
- Write idiomatic Python with comprehensions, generators, decorators, context managers, dataclasses, and Protocols.
- Validate data at trust boundaries with Pydantic and generate JSON Schemas from models.
- Manage dependencies with uv, pyproject.toml, lockfiles, and dependency groups.
- Write concurrent I/O code with asyncio, and know when threads or processes are the right tool.
- Test code with pytest fixtures, parametrization, and mocks.
- Build and test an HTTP API with FastAPI and call APIs with httpx2.
- Use NumPy and pandas for vector math and tabular reports.

## Lessons

| ID | Lesson | What you build | Time | Requires |
|---|---|---|---|---|
| 01.01 | [Python's Mental Model](01-pythons-mental-model/README.md) | Demos of aliasing, mutation, and the mutable-default bug; a safe deep merge | 45 min | Local |
| 01.02 | [Data Structures, Comprehensions, Iterators, and Generators](02-data-structures-and-generators/README.md) | A streaming ticket pipeline with measured memory use | 1 h | Local |
| 01.03 | [Functions, Closures, Decorators, and Context Managers](03-functions-decorators-context-managers/README.md) | `@retry` with exponential backoff, `@memoize`, and context managers | 1 h | Local |
| 01.04 | [Classes, Dataclasses, Protocols, Type Hints, and mypy](04-classes-protocols-type-hints/README.md) | Ticket models, Enums, a Protocol-based notifier, a mypy check | 1 h 15 min | Local |
| 01.05 | [Pydantic for Validation and Structured Data](05-pydantic/README.md) | Webhook validation and an LLM-ready JSON Schema | 1 h | Local |
| 01.06 | [Packaging, Modules, pyproject.toml, uv, and Virtual Environments](06-packaging-and-environments/README.md) | An inspector for this repo's own environment and lockfile | 45 min | Local |
| 01.07 | [asyncio and Concurrency](07-asyncio-and-concurrency/README.md) | Measured threads vs. processes vs. asyncio; a rate-limited fetcher | 1 h 15 min | Local |
| 01.08 | [Testing with pytest](08-testing-with-pytest/README.md) | A tested SLA module with fixtures, parametrization, and mocks | 1 h | Local |
| 01.09 | [HTTP Clients and APIs: httpx2 and FastAPI](09-http-clients-and-fastapi/README.md) | A ticket API and a resilient carrier-API client | 1 h 15 min | Local |
| 01.10 | [NumPy and pandas Essentials](10-numpy-and-pandas/README.md) | Vectorized scoring (580× faster than a loop) and an SLA report | 1 h 15 min | Local |

## Version notes

- **httpx2 instead of httpx.** In 2026 the Pydantic team took over the httpx client as httpx2, with the same API. The AI SDKs used later in the course depend on it, so the course uses it throughout. See 01.09.
- **pandas 3** uses copy-on-write and a dedicated string dtype. See 01.10.

## Industry Reality Check

- **Established:** typed Python with Pydantic at boundaries, pytest, async I/O, and locked dependencies. This is how the major AI SDKs and agent frameworks are written, and you'll read their source with these idioms in mind.
- **Emerging:** free-threaded Python (no GIL), faster type checkers and dataframe engines, and the httpx → httpx2 transition. All are worth watching; none changes what you learned here.
- **Likely hype:** "you don't need to know Python well to build AI apps; the framework does it." Every hard bug in later modules (shared mutable state between agent runs, a blocked event loop, an unvalidated tool argument) is a Python bug, not an AI bug.

## Next module

[Module 02 — What Is AI? Foundations](../02-ai-foundations/README.md)
