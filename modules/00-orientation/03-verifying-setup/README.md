# 00.03 — Verifying Your Setup
> Prerequisites: [00.02](../02-environment-setup/README.md) | Time: 20 min | Requires: local
> Library versions: Python 3.12 standard library only (`scripts/doctor.py`)

## Learning Objectives

You will be able to:

1. Run `make doctor` and read every PASS, WARN, and FAIL line.
2. Fix the common setup failures using the printed fix lines.
3. Explain why the doctor treats missing optional pieces as warnings and not failures.
4. Write your own environment check that returns a structured result.

## Connecting to What You Know

The doctor is a health-check endpoint for your laptop. Like a service's `/health` route, it runs
small independent probes (Is the interpreter right? Is the model server reachable?), reports
each result, and returns an aggregate status that scripts can act on through the exit code.
Separating "degraded" (WARN) from "down" (FAIL) is the same design decision you make when a
service's optional dependency is unavailable.

## The Big Idea (Plain English)

Before a long drive you check the fuel, the tire pressure, and the lights. Some problems stop
the trip, like an empty tank. Others only matter later, like a missing roof rack you won't need
until the campsite. The doctor checks your setup the same way and tells you which problems
matter now.

## Where You've Seen This

Many developer tools ship a "doctor" command that inspects the local environment and prints
fixes, for example mobile and frontend toolchains and package managers. Teams onboarding new
engineers often add a similar script, because "it works on my machine" problems take more time
in a first week than anything else.

## How It Actually Works

### Check flow

```mermaid
flowchart LR
    R[run_checks] --> P[Python 3.12?]
    R --> U[uv on PATH?]
    R --> V[inside .venv?]
    R --> C[core packages importable?]
    R --> G[each dependency group]
    R --> O[Ollama reachable? model pulled?]
    R --> K[API keys present?]
    R --> D[Docker running?]
    R --> X[GPU?]
    P & U & V & C & G & O & K & D & X --> REP[render report]
    REP --> EXIT{any FAIL?}
    EXIT -->|yes| E1[exit 1]
    EXIT -->|no| E0[exit 0]
```

*What to notice:* each check is independent and returns data. Rendering and the exit code are
computed afterwards from that data.

### Severity rules

| Check | FAIL when | WARN when |
|---|---|---|
| Python | not 3.12 | |
| uv | not on PATH | |
| Core packages | `pydantic`, `pydantic_settings`, `httpx2`, or `dotenv` missing | |
| Dependency group | | not installed yet (the WARN names the module that needs it) |
| Ollama | | server unreachable or model not pulled (needed from Module 04) |
| API keys | missing for the provider selected in `GENAI_PROVIDER` | missing but optional |
| Docker, GPU | | absent (a few lessons need them; each says so) |

### Checks return values; they don't print

Every check function returns a `CheckResult(name, status, detail, fix)`. That keeps each check
easy to test, because tests compare return values, and lets one renderer format everything.
Checks that touch the outside world take that dependency as a parameter. For example,
`check_core_packages(installed=...)` accepts a fake `installed` function in tests.

### How "is a package installed?" works

`importlib.util.find_spec("numpy")` asks the import system whether it *could* import `numpy`
without actually importing it. Importing a heavy library just to check that it exists can take
seconds; `find_spec` takes microseconds.

### How the Ollama check works

The doctor sends `GET http://localhost:11434/api/tags` with a 3-second timeout. If the server
answers, the response is JSON listing the downloaded models. Ollama reports names like
`qwen2.5:3b` or `nomic-embed-text:latest`, so the check also accepts names without a `:latest`
suffix.

## Code Walkthrough

`main.py` imports the doctor as a library and builds on its results:

```python
from scripts import doctor

results = doctor.run_checks()  # list[CheckResult]
print(doctor.render(results))
```

`ready_modules()` maps passing checks to the modules you can start. Group checks are named like
`Group 'python'`, so `name.split("'")[1]` extracts the group name. A set comprehension collects
what you have:

```python
have = {"group:" + name.split("'")[1] for name in passing if name.startswith("Group '")}
```

A module is ready when `all(n in have for n in needs)` holds. `all()` of an empty list is
`True`, so Module 00, which needs nothing extra, is always ready once the core packages pass.

## Run It

```bash
make doctor                                                  # the report only
uv run python modules/00-orientation/03-verifying-setup/main.py  # report plus explanation
```

Output (captured in CI after `uv sync`, on a runner without Ollama or a GPU; trimmed):

```text
========================================================================
00.03 Verifying your setup
========================================================================

[Step 1] Run every doctor check
------------------------------------------------------------------------
GenAI: Zero to Agents: environment check
Platform: Linux-7.0.0-1020-azure-x86_64-with-glibc2.43

  PASS  Python version         3.12.16
  PASS  uv                     /opt/hostedtoolcache/uv/0.13.12/x86_64/uv
  PASS  Project environment    .venv is active
  PASS  Core packages          pydantic, pydantic_settings, httpx2, dotenv
  PASS  Group 'python'         installed (Module 01)
  WARN  Group 'ml'             not installed (needed for Module 02)
                               fix: When you reach Module 02: uv sync --group ml
  ...
  WARN  Ollama server          not reachable at http://localhost:11434 (needed from Module 04 unless you use a cloud provider)
                               fix: Install from https://ollama.com/download, then start it with 'ollama serve'.
  WARN  OPENAI_API_KEY         not set (optional, paid)
                               fix: Only needed to try cloud models.
  WARN  ANTHROPIC_API_KEY      not set (optional, paid)
                               fix: Only needed to try cloud models.
  PASS  Docker                 daemon is running
  WARN  GPU                    none detected (only 13.02 full-scale fine-tuning needs one)
                               fix: Use the free Colab path in lesson 13.02.

Summary: 7 pass, 13 warn, 0 fail
Ready to start the course.

[Step 2] Group the results
------------------------------------------------------------------------
  FAIL (0)                     none
  WARN (13)                    Group 'ml', Group 'nlp', Group 'llm', ...
  PASS (7)                     Python version, uv, Project environment, Core packages, ...

[Step 3] What you can start right now
------------------------------------------------------------------------
  ready modules                00, 01

[Step 4] Exit code
------------------------------------------------------------------------
  make doctor would exit with  0 (ok)
  CI systems and scripts read this exit code; 0 means success.
```

## Experiment

1. Stop Ollama (or start it if it's stopped) and rerun. Which lines change, and does the exit code change?
2. Run `GENAI_PROVIDER=anthropic make doctor` without an Anthropic key. Which line becomes FAIL, and what is the exit code (`echo $?`)?
3. Run `GENAI_OLLAMA_MODEL=llama3.2:1b make doctor` to point at a model you haven't pulled. Read the fix line.
4. Time the group checks: in `uv run python`, compare `import importlib.util; importlib.util.find_spec("pandas")` with `import pandas` using `time.perf_counter()`.

## Exercises

Open `exercises.py`.

1. **Easy:** `count_by_status(results)`.
2. **Medium:** `check_free_disk(path, min_gb, usage=...)`: a new check, with the disk-usage function injected so the tests can fake it.
3. **Hard:** `to_markdown(results)`: a Markdown table sorted worst first, with `|` escaped inside cells.

```bash
uv run pytest modules/00-orientation/03-verifying-setup --target=exercises
```

## Common Pitfalls

- **Reading WARN as broken.** Most learners see many WARNs on day one. Only FAIL lines block you.
- **Python version FAIL with `python scripts/doctor.py`.** You ran it with the system interpreter. Use `make doctor` or `uv run python scripts/doctor.py`.
- **Ollama PASS but model WARN.** The server is running but the model isn't downloaded. Run the `ollama pull` command shown in the fix line.
- **Corporate proxies.** If `uv sync` or `ollama pull` time out, set `HTTPS_PROXY` in your shell. The troubleshooting appendix (`docs/troubleshooting.md`) covers proxies in more detail.

## Industry Reality Check

- **Established:** health checks with explicit severity levels and machine-readable exit codes. Every orchestrator, load balancer, and CI system relies on them.
- **Emerging:** environment checks that also verify AI-specific pieces such as model availability, GPU drivers, and API quotas. Teams usually write these themselves today.
- **Likely hype:** one-click "AI dev environments" that promise you never need to understand your setup. When a model server or CUDA driver breaks, you still need to know the layers.

## Key Takeaways

- `make doctor` reports PASS, WARN, or FAIL for each check, plus a fix line for anything that isn't PASS.
- Only FAIL blocks you. WARN lines tell you which module will need the missing piece.
- Checks return data and a separate renderer formats it, which makes every check testable.
- `importlib.util.find_spec` checks that a package is installed without importing it.
- Exit code 0 means no FAIL lines, so scripts and CI can depend on it.

## Go Deeper

- 🛠 **importlib: find_spec**, Python documentation (Intermediate). How the import system locates modules, used by the doctor's package checks. [docs.python.org](https://docs.python.org/3.12/library/importlib.html#importlib.util.find_spec)
- 🛠 **Ollama API reference**, Ollama (Beginner). The HTTP endpoints the doctor and Module 04 call, including `/api/tags`. [github.com](https://github.com/ollama/ollama/blob/main/docs/api.md)
- 🛠 **pytest: monkeypatch**, pytest documentation (Intermediate). Replacing environment variables and functions in tests, the technique used to test the doctor. [docs.pytest.org](https://docs.pytest.org/en/stable/how-to/monkeypatch.html)

## Next

[01.01 — Python's Mental Model](../../01-python-for-developers/01-pythons-mental-model/README.md)
