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

Before a long drive you walk around the car and run through a short checklist: fuel, tire
pressure, lights, oil. Each item is checked on its own; a flat tire tells you nothing about the
oil. Then you sort what you found by how much it matters. An empty tank stops the trip before
it starts. A missing roof rack only matters when you reach the campsite, so you note it and
drive on.

The doctor does the same for your setup. It runs about twenty small checks, each independent of
the others. It sorts every result into one of three bins: PASS (fine), WARN (missing, but only
needed later, and it tells you which module needs it), and FAIL (this blocks you now). Finally,
like the single warning light on a dashboard, it boils everything down to one signal that other
programs can read: an **exit code** of 0 for "ready to go" or 1 for "something blocks you".

The analogy breaks down in two places. A car's checklist is the same for every trip, but the
doctor's severity depends on your configuration: a missing OpenAI key is a WARN by default and
becomes a FAIL if you set `GENAI_PROVIDER=openai`. And you check a car once before leaving, while
you should rerun the doctor whenever you start a new module, because each module adds pieces.

## Where You've Seen This

Many developer tools ship a "doctor" command that inspects the local environment and prints
fixes, for example mobile and frontend toolchains and package managers. Teams onboarding new
engineers often add a similar script, because "it works on my machine" problems take more time
in a first week than anything else.

## How It Actually Works

### The problem: setup errors surface late and look unrelated

Without a check, setup problems show up in the middle of a lesson, disguised as something else.
A missing package appears as `ModuleNotFoundError` on line 14 of a lesson you have never seen.
A stopped model server appears as a connection error deep inside an SDK. The wrong interpreter
appears as a syntax error on a feature that only exists in 3.12. Each takes a few minutes to
trace back to the setup. A doctor moves all of these to one place, before the lesson, with a
one-line fix next to each.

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

The rule behind the table: FAIL only for things every lesson from now on needs, WARN for
things a later module or an optional path needs. If everything missing were a FAIL, a learner
on day one would see a wall of red and could not tell which line matters.

### Checks return values; they don't print

Every check function returns a `CheckResult(name, status, detail, fix)`. That keeps each check
easy to test, because tests compare return values, and lets one renderer format everything.
Checks that touch the outside world take that dependency as a parameter. For example,
`check_core_packages(installed=...)` accepts a fake `installed` function in tests.

`CheckResult` is a frozen **dataclass** (a class whose constructor and comparison methods are
generated from its fields; 01.04 covers them). `status` is typed as
`Literal["PASS", "WARN", "FAIL"]`, so a type checker rejects a typo such as `"PASSED"`.

This split (pure checks, then one renderer, then one exit-code function) is the same layering
you use in a service: business logic returns values, a presentation layer formats them, and a
thin entry point maps them to a protocol-level status. The payoff is that `main.py` in this
lesson can reuse `run_checks()` and compute new views (Steps 2 and 3) without parsing printed
text.

### What an exit code is

Every process, when it ends, hands a small integer to the process that started it. This is its
**exit code** (or exit status). By convention, 0 means success and any other value means
failure; on Unix-like systems the value is in the range 0 to 255. Your shell stores the last one
in `$?` (`$LASTEXITCODE` in PowerShell). `make` stops at the first command that exits non-zero.
CI systems mark a step red when its command exits non-zero. The exit code is the only output
that every tool can read without parsing anything.

In Python the exit code comes from `sys.exit(n)`. The doctor ends with `sys.exit(main())`, and
`main()` returns `exit_code(results)`:

```python
def exit_code(results):
    return 1 if any(r.status == "FAIL" for r in results) else 0
```

Worked example with three results:

| Result | Status | `r.status == "FAIL"` |
|---|---|---|
| Python version | PASS | False |
| Ollama server | WARN | False |
| ANTHROPIC_API_KEY (with `GENAI_PROVIDER=anthropic`) | FAIL | True |

`any(...)` returns `True` at the third item, so the exit code is 1. Remove that result and every
comparison is `False`, so `any` returns `False` and the code is 0. WARN never changes the exit
code, which is why the CI run in "Run It" shows `Summary: 7 pass, 13 warn, 0 fail` and still
exits with `0 (ok)`. Those counts add up to 20 checks: 4 base checks, 11 dependency groups, 1
Ollama line (the model line is skipped when the server is unreachable), 2 API keys, Docker, and GPU.

### How "is a package installed?" works: `find_spec`

`importlib.util.find_spec("numpy")` asks the import system whether it *could* import `numpy`
without actually importing it. Importing a heavy library just to check that it exists can take
seconds; `find_spec` takes microseconds.

To see why, follow what `import numpy` normally does:

1. Look in `sys.modules`, the cache of already-imported modules. If `numpy` is there, use it.
2. Otherwise, ask each **finder** on `sys.meta_path` in turn whether it can locate `numpy`. The
   finders handle built-in modules, frozen modules, and, most importantly, files on `sys.path`.
3. The path-based finder walks the directories on `sys.path` (including `.venv`'s
   site-packages) looking for a `numpy/` package folder or a `numpy.py` file. The first match
   produces a **module spec**: a record holding the name, the file location, and the loader to use.
4. The loader **executes** the module's code, which for a large library imports dozens of
   submodules and loads native extension files.

`find_spec` performs steps 1 to 3 and stops. It returns the spec, or `None` if no finder matched.
Step 4, the expensive one, never runs.

One subtlety affects the doctor. For a dotted name such as `"a2a.client"`, Python must import
the parent package `a2a` first to learn where its submodules live. If `a2a` is not installed,
`find_spec` raises `ModuleNotFoundError` instead of returning `None`. That is why `is_installed`
wraps the call in `try`/`except (ImportError, ValueError)` and treats an exception as "not
installed". The import name can also differ from the package name you install: the
`scikit-learn` package is imported as `sklearn`, and `python-dotenv` as `dotenv`. The doctor
checks import names, because that is what your code uses.

### How the Ollama check works

The doctor sends `GET http://localhost:11434/api/tags` with a 3-second timeout. If the server
answers, the response is JSON listing the downloaded models. Ollama reports names like
`qwen2.5:3b` or `nomic-embed-text:latest`, so the check also accepts names without a `:latest`
suffix.

The function distinguishes "unreachable" from "reachable but model missing" by its return type:
`fetch_ollama_models` returns `None` when the request fails (connection refused, timeout, or
invalid JSON) and a list (possibly empty) when the server answered. A **timeout** is essential
here: without one, a firewall that silently drops packets would make the doctor hang for minutes.

Worked example of the name matching. Suppose the server reports
`["nomic-embed-text:latest", "qwen2.5:3b"]`:

| Step | Value |
|---|---|
| `set(models)` | `{"nomic-embed-text:latest", "qwen2.5:3b"}` |
| `{m.removesuffix(":latest") ...}` | `{"nomic-embed-text", "qwen2.5:3b"}` |
| union, `names` | `{"nomic-embed-text:latest", "nomic-embed-text", "qwen2.5:3b"}` |
| `"qwen2.5:3b" in names` | True: PASS |
| `"nomic-embed-text" in names` | True: PASS |
| `"llama3.2:1b" in names` | False: WARN, fix `ollama pull llama3.2:1b` |

### How settings reach the checks

`load_env()` reads `.env` into a dict and then calls `values.update(os.environ)`. `update`
overwrites keys that already exist, so a real environment variable replaces the `.env` value
for the same key. That is the same precedence as `common/config.py` in 00.02, implemented in
four lines with the standard library, so the doctor works even before `uv sync`.

### Worked example: `ready_modules` on the CI run

`main.py` turns the results into a list of modules you can start. Using the "Run It" output:

1. `passing` is the set of names with status PASS. It includes `"Core packages"` and
   `"Group 'python'"`, and not `"Group 'ml'"`, `"Ollama server"`, or `"Ollama model"`.
2. `have` keeps only group names: `"Group 'python'".split("'")` is
   `["Group ", "python", ""]`, and item `[1]` is `"python"`, so `have` includes `"group:python"`.
3. `"ollama"` is not added, because the server check did not pass.
4. Each module is ready when `all(n in have for n in needs)` holds:

| Module | needs | all present? |
|---|---|---|
| 00 | `[]` | `all([])` is True |
| 01 | `["group:python"]` | True |
| 02 | `["group:ml"]` | False |
| 03 | `["group:nlp"]` | False |
| 04 | `["group:llm", "ollama"]` | False |

The result is `00, 01`, which matches `ready modules 00, 01` in the output.

### Why it is designed this way

- **Standard library only.** The doctor must run when things are broken, including before any
  package is installed. A doctor that imports pydantic cannot diagnose a missing pydantic.
- **Data first, printing last.** A check that printed directly could only be tested by capturing
  output, and `main.py` could not reuse it. Returning `CheckResult` values avoids both problems.
- **Three levels instead of two.** With only pass and fail, the doctor would have to either fail
  on optional pieces (noisy, and CI would break) or hide them (learners would discover them
  mid-lesson). WARN carries the "needed later, and here is when" message.
- **Injected dependencies.** `installed`, `version`, `prefix`, and `models` are parameters with
  real defaults. Tests pass fakes, so every branch can be tested without uninstalling anything.

### Variants you will meet later

The same pattern appears in production as **liveness** and **readiness** probes: a liveness
probe says "the process is alive", and a readiness probe says "it can serve traffic now". A
container orchestrator restarts a container that fails liveness and stops routing to one that
fails readiness. A service health endpoint that reports "degraded" separately from "down" is
the WARN/FAIL split applied to a running server, and the production modules return to it.

### Failure modes and limits

- **A check can pass while the real thing fails.** `find_spec` proves a package is importable, not
  that it works; a broken native extension only fails on real import. Ollama answering
  `/api/tags` does not prove the model fits in memory.
- **The doctor checks this interpreter only.** Run it with the system Python and it reports on
  the system Python, which is why the Python version line FAILs there.
- **Network checks depend on the network.** A slow machine or VPN can push the Ollama request past
  3 seconds and produce a WARN for a server that is actually running. Rerun it, or test with
  `ollama list`.

### Check your understanding

1. You set `GENAI_PROVIDER=openai` without adding a key, so one line becomes FAIL. What exit code does `make doctor` return, and what happens to a `make` target that runs it as its first command?

   <details><summary>Answer</summary>

   Exit code 1, because `any(...)` finds a FAIL. `make` stops at the first command that exits
   non-zero, so later commands in that target do not run.

   </details>

2. Why does `is_installed("a2a.client")` need a `try`/`except`, while `is_installed("numpy")` would not?

   <details><summary>Answer</summary>

   For a dotted name, `find_spec` imports the parent package first. If `a2a` is missing, that
   import raises `ModuleNotFoundError`. For a top-level name, a missing package just returns `None`.

   </details>

3. Ollama reports `["qwen2.5:3b"]` and you set `GENAI_OLLAMA_MODEL=qwen2.5:3b:latest`. PASS or WARN?

   <details><summary>Answer</summary>

   WARN. The code strips `:latest` from the server's names, not from your setting.
   `names` is `{"qwen2.5:3b"}`, and `"qwen2.5:3b:latest"` is not in it.

   </details>

4. If no dependency groups pass but core packages do, which modules does `ready_modules` return?

   <details><summary>Answer</summary>

   Only `00`. Its needs list is empty and `all([])` is `True`. Every other module needs at least
   one group.

   </details>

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
