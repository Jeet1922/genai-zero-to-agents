# 01.06 — Packaging, Modules, pyproject.toml, uv, and Virtual Environments
> Prerequisites: [01.05](../05-pydantic/README.md) | Time: 45 min | Requires: local
> Library versions: Python 3.12 (`tomllib`, `importlib.metadata`), uv 0.13

## Learning Objectives

You will be able to:

1. Explain modules, packages, `__init__.py`, and how `import` finds code through `sys.path`.
2. Use the `if __name__ == "__main__":` guard and say why every lesson has one.
3. Read a `pyproject.toml`: project metadata, dependencies, dependency groups, and tool settings.
4. Use uv to add, lock, sync, and run, and explain what `uv.lock` guarantees.
5. Diagnose "module not found" and "wrong version" problems by inspecting the environment.

## Connecting to What You Know

| Concept here | What it corresponds to |
|---|---|
| module (`.py` file) | a compilation unit or source file |
| package (folder with `__init__.py`) | a namespace or library |
| `pyproject.toml` | the build and dependency manifest |
| `uv.lock` | the lockfile with exact transitive versions and hashes |
| `.venv/` | a project-local dependency directory plus an interpreter link |
| dependency group | a build profile or scope (dev, test, optional features) |
| `sys.path` | the class path or module search path |

## The Big Idea (Plain English)

A recipe (`pyproject.toml`) says "flour, about two cups". The shopping receipt (`uv.lock`)
records the exact brand and bag size you bought. When a friend wants the same cake, you give
them the receipt, not the recipe. Each kitchen (virtual environment) has its own pantry, so one
project's ingredients never mix with another's.

## Where You've Seen This

AI libraries move fast and depend on each other tightly: a new LangChain release can require a
new Pydantic, and a PyTorch build must match your CUDA driver. Teams that don't lock dependencies
see "works on my machine" failures weekly. This course uses one uv project with a committed
lockfile and per-module dependency groups, so everyone, including CI, runs the exact same
versions and a Module 01 learner never downloads PyTorch.

## How It Actually Works

### Imports and `sys.path`

```mermaid
flowchart TB
    I["import common.llm"] --> C{"'common.llm' in sys.modules?"}
    C -->|yes| R[return the cached module]
    C -->|no| S[search sys.path entries in order]
    S --> P1["1: the script's folder"]
    S --> P2["2: site-packages of the active environment<br/>(includes this repo, installed editable)"]
    P2 --> F[found common/__init__.py, then common/llm/__init__.py]
    F --> E[execute the module once, cache it in sys.modules]
```

*What to notice:* a module's top-level code runs **once**, on first import. Later imports get
the cached object from `sys.modules`.

- A **module** is a `.py` file. A **package** is a folder with an `__init__.py`, which runs when the package is first imported and often re-exports names (`from common.llm import get_provider` works because `common/llm/__init__.py` imports it).
- `uv sync` installs this repository into `.venv` in editable mode, so `import common` works from any script, and edits to `common/` take effect immediately.
- Lesson folders start with digits and contain hyphens (`01-pythons-mental-model`), so they're *not* importable packages. That's deliberate: lessons are standalone scripts. Tests load them by file path (see the root `conftest.py`).

### `__name__ == "__main__"`

When you run `python main.py`, that file's `__name__` is `"__main__"`. When a test imports it,
`__name__` is the module's name. Putting `main()` behind the guard means importing a lesson has
no side effects, so tests can call its functions directly.

### pyproject.toml, section by section

| Section | Purpose in this repo |
|---|---|
| `[project]` | name, version, `requires-python = ">=3.12,<3.13"`, core dependencies |
| `[dependency-groups]` | `dev`, `python`, and later `ml`, `nlp`, `llm`, ... |
| `[build-system]` | how to build the installable package (hatchling) |
| `[tool.ruff]`, `[tool.mypy]`, `[tool.pytest.ini_options]` | tool settings, in one place |

Declared versions are ranges (`pydantic>=2.10,<3`). The lockfile turns them into exact pins.

### uv commands you will use

| Command | What it does |
|---|---|
| `uv sync` | make `.venv` match `uv.lock` exactly (core + `dev`) |
| `uv sync --inexact --group python` | also install a group, keeping what's already there |
| `uv add httpx2` / `uv add --group nlp tiktoken` | add a dependency and update the lockfile |
| `uv lock` | re-resolve and rewrite `uv.lock` |
| `uv run <cmd>` | run inside `.venv` (it syncs first if needed) |
| `uv tree` | show the dependency tree |
| `uv python install 3.12` | download a Python build |

### What the lockfile guarantees

`uv.lock` records every package, direct and transitive (38 at this point), with an exact version
and file hashes. Two machines that run `uv sync` against the same lockfile get identical
environments. Hashes also protect against a tampered download.

## Code Walkthrough

- Step 1 compares `sys.prefix` (the active environment) with `sys.base_prefix` (the Python it was created from). They differ inside a virtual environment.
- Step 2 shows that `common` was loaded from the repo, and that `common.llm` isn't loaded until something imports it. Lazy imports keep startup fast.
- Step 3 parses `pyproject.toml` with `tomllib` (standard library since 3.11) and normalizes requirement names with a regular expression.
- Step 4 parses `uv.lock`, which is also TOML, and compares locked versions with what `importlib.metadata.version()` reports as installed. A mismatch would mean the environment is out of sync.

## Run It

```bash
uv run python modules/01-python-for-developers/06-packaging-and-environments/main.py
```

Output (captured in CI):

```text
[Step 1] Which interpreter and environment is running this?
------------------------------------------------------------------------
  sys.executable               .venv/bin/python
  sys.prefix (the venv)        .venv
  in a virtual environment?    True
  site-packages                site-packages

[Step 2] How `import common` was resolved
------------------------------------------------------------------------
  common.__file__              common/__init__.py
  this file's __name__         __main__
  'common.llm' imported yet?   False
  first sys.path entry         modules/01-python-for-developers/06-packaging-and-environments
  modules already loaded       310

[Step 3] pyproject.toml: what the project declares
------------------------------------------------------------------------
  name / version               genai-zero-to-agents 0.1.0
  requires-python              >=3.12,<3.13
  core dependencies            ['httpx2', 'pydantic', 'pydantic-settings', 'python-dotenv']
  group   packages
  ------  ----------------------------------
  dev     mypy, pytest, pytest-asyncio, ruff
  python  fastapi, uvicorn, numpy, pandas

[Step 4] uv.lock: what is actually pinned
------------------------------------------------------------------------
  packages in the lockfile     38
  core package       locked  installed
  -----------------  ------  ---------
  httpx2             2.17.1  2.17.1
  pydantic           2.14.4  2.14.4
  pydantic-settings  2.16.4  2.16.4
  python-dotenv      1.2.4   1.2.4
  transitive (examples)        ['annotated-doc', 'annotated-types', 'anyio', 'ast-serialize', 'click', 'colorama']
```

The package counts grow as later modules add dependency groups.

## Experiment

1. Run `uv tree --depth 2`. Which core package pulls in `annotated-types`?
2. Run `python3 modules/01-python-for-developers/06-packaging-and-environments/main.py` (system Python, not `uv run`). Read the error and connect it to the `sys.path` diagram.
3. Add `print("importing!")` at the top of `common/utils.py`, then run any lesson. How many times does it print, even though several modules import `common.utils`?
4. Run `uv add --group python rich`, look at the `git diff` of `pyproject.toml` and `uv.lock`, then undo it with `uv remove --group python rich`.

## Exercises

Open `exercises.py`.

1. **Easy:** `parse_requirement(spec)`: split `"Pydantic_Settings >= 2.6"` into a normalized name and a specifier.
2. **Medium:** `groups_for(package, pyproject)`: where is a package declared?
3. **Hard:** `unlocked_requirements(pyproject, lock)`: find declared packages missing from the lockfile. The test runs it against this repository.

```bash
uv run pytest modules/01-python-for-developers/06-packaging-and-environments --target=exercises
```

## Common Pitfalls

- **`pip install` into the wrong interpreter.** Always use `uv add` or `uv sync`, and run code with `uv run`.
- **Editing `pyproject.toml` without `uv lock`.** CI here checks the lockfile, and regenerates it on feature branches.
- **Naming your file after a library.** A local `pydantic.py` or `random.py` shadows the real module, because the script's folder comes first on `sys.path`.
- **Circular imports.** Module A imports B at the top while B imports A. Move shared code into a third module, or import inside the function.
- **Committing `.venv/`.** It's machine-specific, so commit `uv.lock` instead.

## Industry Reality Check

- **Established:** `pyproject.toml` as the single project file, lockfiles, and isolated environments. These are standard across the Python ecosystem.
- **Emerging:** uv itself, a fast all-in-one tool that replaces several older ones. It is widely adopted, but some teams still use pip-tools, Poetry, or conda, especially for GPU stacks.
- **Likely hype:** "dependency problems are solved." GPU libraries (CUDA builds of PyTorch, bitsandbytes) still need care. `docs/troubleshooting.md` covers the common cases.

## Key Takeaways

- Imports search `sys.path` in order and cache modules in `sys.modules`. Module code runs once.
- `if __name__ == "__main__":` keeps imports free of side effects, which keeps code testable.
- `pyproject.toml` declares ranges and `uv.lock` pins exact versions. Commit both.
- Dependency groups keep each module's install small. Add `--inexact` to keep earlier groups.
- When something can't be imported, check `sys.executable`, `sys.path`, and `uv sync` first.

## Go Deeper

- 🛠 **Modules**, Python Tutorial (Beginner). Modules, packages, `__name__`, and the module search path. [docs.python.org](https://docs.python.org/3.12/tutorial/modules.html)
- 🛠 **Writing your pyproject.toml**, Python Packaging User Guide (Intermediate). Every standard `[project]` field explained. [packaging.python.org](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
- 🛠 **uv: Locking and syncing**, Astral (Intermediate). How `uv lock` and `uv sync` work, including exact and inexact syncs. [docs.astral.sh](https://docs.astral.sh/uv/concepts/projects/sync/)
- 📄 **PEP 735: Dependency Groups in pyproject.toml** (Intermediate). The standard behind `[dependency-groups]`. [peps.python.org](https://peps.python.org/pep-0735/)

## Next

[01.07 — asyncio and Concurrency](../07-asyncio-and-concurrency/README.md)
