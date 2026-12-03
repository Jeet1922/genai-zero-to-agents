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

Think of baking a cake from a recipe. The recipe (`pyproject.toml`) says what you need in loose
terms: "flour, any brand; butter, at least 80% fat; baking powder". Two people following the same
recipe a month apart can buy different products and get different cakes. So the first time you
shop, you keep the receipt (`uv.lock`). It records the exact brand, bag size, and batch number of
every item, including things the recipe never mentioned, like the yeast that came inside the
pre-mixed flour. When a friend wants your exact cake, you give them the receipt, not the recipe.
The receipt even lists a seal number for each package, so your friend can tell if a bag was
opened and swapped on the way.

Each project gets its own kitchen (a **virtual environment**, the `.venv/` folder) with its own
pantry. One project's flour never ends up in another project's cake, and you can throw a kitchen
away and rebuild it from the receipt in seconds. Inside the kitchen, when the cook asks for
"sugar", they look on the shelves in a fixed order (the counter, then the pantry) and use the
first jar labelled "sugar" they find. That is how `import` works: it searches a list of folders
(`sys.path`) in order and takes the first match. Once a jar is open, it stays on the counter
(`sys.modules`), so the next request for sugar doesn't search again.

The analogy breaks down in two places. First, kitchens here are not fully separate buildings:
every virtual environment shares the same underlying Python interpreter and the operating
system's libraries and drivers, which is why GPU libraries can still clash with the machine.
Second, a shopping receipt records what you happened to buy, while `uv lock` *calculates* a set of
versions that all fit together, by solving the recipe's constraints, including the constraints
each ingredient brings with it.

## Where You've Seen This

AI libraries move fast and depend on each other tightly: a new LangChain release can require a
new Pydantic, and a PyTorch build must match your CUDA driver. Teams that don't lock dependencies
see "works on my machine" failures weekly. This course uses one uv project with a committed
lockfile and per-module dependency groups, so everyone, including CI, runs the exact same
versions and a Module 01 learner never downloads PyTorch.

## How It Actually Works

### The problem

Two things go wrong in a Python project without the ideas in this lesson.

**Shared, drifting dependencies.** Suppose every project on your laptop installs packages into one
global location. Project A was written against Pydantic 1 and project B needs Pydantic 2. Only
one version can be installed in one place, so one project breaks. Now add time: `pyproject.toml`
in this repo says `pydantic>=2.10,<3`. A teammate who installed in the month 2.10 came out got
2.10; you install today and get a later 2.x; CI installs next month and gets whatever is newest
then. All three satisfy the range, and all three can behave differently. Multiply that by every
**transitive dependency** (a package your dependencies depend on, which you never named) and you
get "works on my machine".

**Confusing imports.** You run a script and get `ModuleNotFoundError: No module named 'common'`,
even though `common/` is right there in the repo. Or you create a scratch file called
`pydantic.py` and suddenly `from pydantic import BaseModel` fails. Both come from not knowing how
Python decides which file an `import` means.

### Intuition, built step by step

**Step 1: a module is a file that runs once.** When Python imports `utils.py`, it executes the
file top to bottom. Every name the file defines (functions, classes, variables) becomes an
attribute of a **module object**. `import utils` then binds the name `utils` to that object.

**Step 2: imports are cached.** Python keeps every loaded module in a dict, `sys.modules`, keyed
by its full dotted name. The second `import utils` anywhere in the program finds the entry and
returns the same object without touching the disk. Experiment 3 lets you watch this happen.

**Step 3: imports search a list of folders.** If the name isn't cached, Python looks through the
folders in `sys.path`, in order, and uses the first match. The first entry is the folder of the
script you ran. After that come the standard library folders and then the environment's
`site-packages` folder, where installed packages live.

**Step 4: packages are folders.** A folder with an `__init__.py` is a **package**. `import
common.llm` first imports `common` (running `common/__init__.py`), then looks for `llm` *inside*
the `common` folder only, not on all of `sys.path`.

**Step 5: an environment is a Python plus its own `site-packages`.** A virtual environment is a
small folder that points at an existing interpreter and has its own `site-packages`. Running
`.venv/bin/python` makes that folder's `site-packages` the one on `sys.path`. Packages installed
there are invisible to every other environment.

**Step 6: declare loosely, lock exactly.** `pyproject.toml` lists what the project needs as
version ranges. A **resolver** reads those ranges, plus the ranges each dependency declares for
its own dependencies, and finds one exact version of every package that satisfies all of them.
It writes the answer to `uv.lock`. `uv sync` then makes `.venv` match the lockfile exactly.

### Precise definitions

- A **module** is one `.py` file loaded as a module object. Its `__name__` is its dotted import
  name, or `"__main__"` when it is the script you ran.
- A **package** is a module that can contain submodules. A **regular package** is a folder with an
  `__init__.py`. Its `__path__` attribute lists the folder(s) searched for submodules. A
  **namespace package** is a folder without `__init__.py`; it works, but is meant for splitting one
  package across several installs, so this repo always uses `__init__.py`.
- **`sys.modules`** is the dict of every module imported so far, keyed by dotted name.
- **`sys.path`** is the list of folders searched for top-level modules. It is built at startup
  from the script's folder (or the current folder for `python -m`), the `PYTHONPATH` environment
  variable, the standard library, and `site-packages`.
- A **finder** is an object that, given a module name, locates it and returns a **module spec**
  (where the module is and which **loader** will execute it). `sys.meta_path` lists the finders
  tried in order: on Python 3.12 these are the built-in module finder, the frozen module finder,
  and the `PathFinder`, which walks `sys.path`.
- **`site-packages`** is the folder of an environment where installers put third-party packages.
  A **`.pth` file** in it lists extra folders that the `site` module adds to `sys.path` at startup.
- A **virtual environment** is a folder containing a `pyvenv.cfg` file, a `bin/python` link to a
  base interpreter, and a private `site-packages`. Inside one, `sys.prefix` (the environment) is
  different from `sys.base_prefix` (the interpreter it was created from). Step 1 checks exactly
  that.
- A **distribution** is what you install from the package index (PyPI): a name, a version, and
  files. Its name can differ from the name you import. `python-dotenv` is imported as `dotenv`, and
  `pydantic-settings` as `pydantic_settings`.
- A **wheel** is a ready-to-install archive of a distribution, often built for one platform. A
  **source distribution** (sdist) must be built on your machine first.
- A **version specifier** is a constraint such as `>=2.10,<3` (both must hold), `==2.14.4`
  (exactly), or `~=2.6` (at least 2.6 and below 3). Versions compare number by number, so `2.10` is
  newer than `2.9`.
- A **resolver** is the algorithm that chooses one version per distribution so that every
  specifier in the whole dependency graph is satisfied. A **lockfile** records its answer: exact
  versions, where each file came from, and a **hash** (a SHA-256 fingerprint) of each file.
- **Syncing** makes an environment contain exactly what the lockfile lists. An **editable
  install** installs a project so that `import` loads its source files directly from the repo,
  instead of copies; edits take effect without reinstalling.
- A **dependency group** is a named list of extra requirements in `[dependency-groups]` (PEP 735),
  installed only when asked for.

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

- A package's `__init__.py` runs when the package is first imported and often re-exports names (`from common.llm import get_provider` works because `common/llm/__init__.py` imports it).
- `uv sync` installs this repository into `.venv` in editable mode, so `import common` works from any script, and edits to `common/` take effect immediately.
- Lesson folders start with digits and contain hyphens (`01-pythons-mental-model`), so they're *not* importable packages. That's deliberate: lessons are standalone scripts. Tests load them by file path (see the root `conftest.py`).

### Worked example by hand: resolving one import

Trace what happens when you run
`uv run python modules/01-python-for-developers/06-packaging-and-environments/main.py`
and line `import common` executes for the first time.

1. **Startup builds `sys.path`.** Python puts the script's folder first. The "Run It" output
   confirms it: `first sys.path entry modules/01-python-for-developers/06-packaging-and-environments`.
   Then come the standard library folders and `.venv`'s `site-packages`. While processing
   `site-packages`, the `site` module reads the `.pth` file that the editable install left there
   and appends the repository root to `sys.path`.
2. **Cache check.** Python looks up `"common"` in `sys.modules`. It is not there yet.
3. **Finders.** Python asks each finder in `sys.meta_path` in turn. The built-in finder knows
   modules compiled into the interpreter (such as `sys`); `common` isn't one. The frozen finder
   says no. `PathFinder` takes over and walks `sys.path`.
4. **Walk `sys.path`.** For each folder, it checks for a `common/` folder with `__init__.py`, or
   a `common.py` file, or a compiled extension module named `common`:

   | `sys.path` entry | Found? |
   |---|---|
   | the lesson folder | no |
   | standard library folders | no |
   | `.venv/.../site-packages` | no |
   | the repo root (added by the `.pth` file) | yes: `common/__init__.py` |

5. **Create and cache before running.** Python creates an empty module object, stores it in
   `sys.modules["common"]`, and *then* executes `common/__init__.py` inside it. Storing it first is
   what makes circular imports partly work, and also what produces their confusing errors (see
   Failure modes).
6. **Bind the name.** The `import` statement binds `common` in `main.py`'s namespace. The output
   shows `common.__file__ common/__init__.py`.

Now `import common.llm` somewhere later:

7. `sys.modules["common"]` exists, so the parent is reused with no search.
8. Python looks for `llm` only in `common.__path__` (the `common/` folder), finds
   `llm/__init__.py`, executes it, caches it as `sys.modules["common.llm"]`, and sets the attribute
   `common.llm`.

This lesson's `main.py` never imports `common.llm`, which is why the output says
`'common.llm' imported yet? False`. Every module the interpreter, the standard library, and
`common` have loaded so far is in the cache: `modules already loaded 310`.

**The shadowing case.** Put a file named `pydantic.py` in the lesson folder and repeat the trace
for `import pydantic`. Step 4 now stops at the first row: the lesson folder contains
`pydantic.py`. Python loads *your* file, and `from pydantic import BaseModel` fails because your
file has no `BaseModel`. The real package in `site-packages` is never reached.

```mermaid
sequenceDiagram
    participant Code as main.py
    participant SM as sys.modules
    participant PF as PathFinder
    participant FS as sys.path folders
    Code->>SM: "common" cached?
    SM-->>Code: no
    Code->>PF: find_spec("common")
    PF->>FS: lesson folder? stdlib? site-packages? repo root?
    FS-->>PF: repo root has common/__init__.py
    PF-->>Code: module spec + loader
    Code->>SM: insert empty module "common"
    Code->>Code: execute common/__init__.py
    Code->>SM: "common.llm" later: search only common.__path__
```

*What to notice:* the expensive search happens once per module; afterwards every import is a
dict lookup in `sys.modules`.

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

### Worked example by hand: from ranges to a lockfile

Take a tiny, made-up project so every step fits on the page. It declares two requirements:

```toml
dependencies = ["alpha>=2.0,<3", "beta>=1.4"]
```

The package index offers these versions. `beta 1.6` declares its own requirement on `alpha`:

| Distribution | Versions available | Its own requirements |
|---|---|---|
| alpha | 2.0, 2.4, 2.7, 3.1 | none |
| beta | 1.4 | none |
| beta | 1.6 | `alpha<2.5` |

A resolver works roughly like this, preferring the newest version that fits:

1. **Pick `beta`.** Versions satisfying `>=1.4`: 1.4 and 1.6. Choose the newest, 1.6.
2. **Add `beta 1.6`'s requirement.** `alpha` is now constrained by `>=2.0,<3` (from the project)
   *and* `<2.5` (from beta). The intersection is "at least 2.0 and below 2.5".
3. **Pick `alpha`.** Check each version: 2.0 fits, 2.4 fits, 2.7 fails `<2.5`, 3.1 fails `<3`.
   Choose the newest that fits, 2.4.
4. **Every constraint holds**, so the resolution is `alpha==2.4`, `beta==1.6`.

Notice that the newest `alpha` (2.7) was *not* chosen, because a transitive constraint ruled it
out. Now change one fact: suppose `beta 1.6` required `alpha<2.0` instead. Step 2 gives "at least
2.0 and below 2.0", which no version satisfies. The resolver **backtracks**: it undoes the choice
of `beta 1.6`, tries `beta 1.4` (which has no requirement on `alpha`), and then picks `alpha 2.7`,
the newest version below 3. The final answer has an older `beta` and a newer `alpha`. Finding
such answers in a graph of dozens of packages is a search problem, and it is the main work
`uv lock` does.

The resolver writes one entry per package to the lockfile. For the real `pydantic` in this
repository, the entry looks like this (URLs and most of the hash removed):

```toml
[[package]]
name = "pydantic"
version = "2.14.4"
dependencies = [
    { name = "annotated-types" },
    { name = "pydantic-core" },
    { name = "typing-extensions" },
    { name = "typing-inspection" },
]
wheels = [
    { hash = "sha256:653a2ad9...", size = 494865 },
]
```

The declared range `pydantic>=2.10,<3` became the exact version `2.14.4`, and the step 4 output
shows that the installed version matches the locked one. The four packages under `dependencies`
were never named in `pyproject.toml`; they entered the lockfile as transitive dependencies. On
`uv sync`, uv downloads the wheel, computes its SHA-256, and refuses to install it if the result
differs from the recorded hash.

```mermaid
flowchart LR
    PY["pyproject.toml<br/>ranges you wrote"] --> LOCK["uv lock<br/>(resolver)"]
    IDX["package index<br/>available versions + their requirements"] --> LOCK
    LOCK --> UL["uv.lock<br/>exact versions + hashes, committed"]
    UL --> SYNC["uv sync"]
    SYNC --> VENV[".venv/<br/>installed files, not committed"]
```

*What to notice:* only `uv lock` reads the package index to make decisions; `uv sync` just
reproduces what the lockfile already says, so every machine gets the same `.venv`.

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
environments. Hashes also protect against a tampered download. Versions change only when someone
runs `uv lock` (or `uv add`, which locks) and commits the new file, so upgrades become reviewable
diffs.

### Why it is designed this way

- **Ranges in `pyproject.toml`, pins in the lockfile.** A library that pinned `pydantic==2.14.4`
  could never be installed next to another library that pinned `pydantic==2.14.3`. Ranges let many
  packages share one environment. An application, though, wants every install identical. Keeping
  both files gives a flexible declaration and a reproducible install.
- **One environment per project.** A global install forces every project onto the same versions
  and often needs administrator rights. A per-project `.venv` is cheap to create (uv links files
  from a shared cache), safe to delete, and never touches other projects.
- **Caching modules in `sys.modules`.** Running a module once and sharing the object means every
  part of the program sees the same module state (one settings object, one registry), and repeated
  imports cost a dict lookup instead of a disk search.
- **Searching the script's folder first.** It lets a small script import its sibling files with no
  setup. The price is shadowing, described below.
- **Hashes in the lockfile.** A version number says what you *asked for*; a hash proves you *got*
  those exact bytes, even if a mirror or a cache was tampered with.

### Variants and related ideas

- **pip with `requirements.txt`**: the older, still common setup. `pip freeze` output acts as a
  simple lockfile, but without hashes or cross-platform resolution unless you add tools.
- **pip-tools, Poetry, PDM**: other resolver-plus-lockfile tools with the same two-file idea.
- **conda**: also manages non-Python binaries (compilers, GPU runtimes), which is why some ML teams
  use it.
- **`python -m package.module`**: runs a module by import name; `sys.path[0]` becomes the current
  folder instead of the script's folder.
- **The `src/` layout**: puts the package under `src/` so the repo root can't shadow the installed
  package in tests.
- **Inline script metadata (PEP 723)**: a comment block at the top of a single script declaring its
  dependencies, runnable with `uv run`.
- **Later in the course:** Module 02 adds the `ml` group with PyTorch from a CPU-only index, and
  Module 14 builds a Docker image from `uv.lock` so production runs the same versions as CI.

### Failure modes and limits

- **Shadowing.** A local file named like a library (`pydantic.py`, `random.py`, `test.py`) wins
  because the script's folder is first on `sys.path`. Symptom: `ImportError: cannot import name
  'X' from 'pydantic' (/your/folder/pydantic.py)`. The path in the message gives it away.
- **Circular imports.** Module `a` imports `b`, and `b` imports `a` at top level. Because `a` is in
  `sys.modules` before it finishes running (step 5 of the trace), `b` gets a half-built `a`.
  Symptom: `ImportError: cannot import name 'x' from partially initialized module 'a' (most likely
  due to a circular import)`.
- **Wrong interpreter.** `python3 main.py` uses the system Python, whose `sys.path` has no `.venv`
  and no repo root, so `import common` fails (Experiment 2). Check `sys.executable` first.
- **Lock drift.** Editing `pyproject.toml` without running `uv lock` leaves the two files
  disagreeing; exercise 3 detects exactly that.
- **No solution.** If two packages require non-overlapping ranges of a third, the resolver reports
  a conflict and writes nothing. You must relax a range or change a package version.
- **Platform-specific wheels.** A lockfile pins versions, but some packages ship different builds
  per operating system or GPU driver. The environment matches the lockfile, yet the machine can
  still lack a matching driver.
- **Import name ≠ distribution name.** `uv add python-dotenv` then `import dotenv`. Searching for
  the wrong name wastes time.

### Check your understanding

1. Two different modules in one program both run `import common.utils`. How many times does the
   top-level code of `common/utils.py` run, and where is the result stored?

   <details><summary>Answer</summary>

   Once. After the first import the module object lives in `sys.modules` under its dotted name, and
   the second import returns that same object without executing the file again.

   </details>

2. A project declares `alpha>=2.0,<3` and `beta>=1.4`. The newest `beta` requires `alpha<2.5`.
   Available `alpha` versions are 2.0, 2.4, 2.7, and 3.1. Which `alpha` gets locked, and why not 2.7?

   <details><summary>Answer</summary>

   2.4. The project allows 2.0 to below 3, and `beta` narrows that to below 2.5. The newest version
   in that intersection is 2.4. Version 2.7 satisfies the project's range but breaks `beta`'s
   constraint.

   </details>

3. A teammate says "we don't need `uv.lock`, `pyproject.toml` already lists the versions". What do
   you reply?

   <details><summary>Answer</summary>

   `pyproject.toml` lists ranges and only direct dependencies. Resolving those ranges on different
   days gives different versions, and transitive dependencies aren't listed at all. The lockfile
   records one exact version and hash for every package, so every machine installs the same bytes.

   </details>

4. `from pydantic import BaseModel` fails with an error mentioning `/home/you/scratch/pydantic.py`.
   What happened?

   <details><summary>Answer</summary>

   The script's folder is first on `sys.path`, and it contains a file named `pydantic.py`. Python
   imported that file instead of the installed package. Rename the file and delete any
   `__pycache__` next to it.

   </details>

5. Why does `import common` work under `uv run` but fail with the system `python3`?

   <details><summary>Answer</summary>

   Under `uv run`, the interpreter is `.venv/bin/python`. Its `site-packages` holds the `.pth` file
   from the editable install, which adds the repo root to `sys.path`. The system interpreter has a
   different `site-packages` with no such entry, so no `sys.path` folder contains `common/`.

   </details>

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
- **Naming your file after a library.** A local `pydantic.py` or `random.py` shadows the real module, because the script's folder comes first on `sys.path`. The error message shows the path of the file that was really imported.
- **Circular imports.** Module A imports B at the top while B imports A. Move shared code into a third module, or import inside the function. The error says "partially initialized module".
- **Searching for the distribution name in code.** You install `python-dotenv` but import `dotenv`; you install `pydantic-settings` but import `pydantic_settings`.
- **Comparing versions as strings.** `"2.10" < "2.9"` is `True` for strings, but version 2.10 is newer. Let the tools compare versions.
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
