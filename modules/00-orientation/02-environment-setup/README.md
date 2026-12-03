# 00.02 — Environment Setup
> Prerequisites: [00.01](../01-how-to-use-this-course/README.md) | Time: 30–60 min (mostly downloads) | Requires: local
> Library versions: Python 3.12, uv 0.13, Ollama (latest), standard library only for this lesson

## Learning Objectives

You will be able to:

1. Install uv and use it to get Python 3.12 and the course's dependencies into a project-local virtual environment.
2. Install Ollama and download a small local model.
3. Configure optional cloud providers in `.env` without committing secrets.
4. Explain what `uv sync`, `uv run`, and dependency groups do.

## Connecting to What You Know

uv is the course's package manager, environment manager, and Python installer in one tool.
`pyproject.toml` declares dependencies, `uv.lock` pins every transitive version, and `uv sync`
makes the local environment match the lockfile exactly. If you have used a lockfile-based
package manager, a build tool that downloads a pinned toolchain, or a container image with
pinned layers, this is the same idea.

A **virtual environment** (`.venv/`) is a folder with its own interpreter link and its own
installed packages, isolated from other projects. It plays the role of a project-local
dependency directory.

`.env` follows the twelve-factor rule of keeping config in the environment. The code reads
settings from environment variables, and `.env` is a convenient local way to set them.

## The Big Idea (Plain English)

Before cooking, a chef sets up their station. They fetch the exact knives and pans the menu
needs, measure the ingredients into small bowls, and light the stove. Your station for this
course has three parts, and each maps to one step of that setup.

First, the ingredients. uv reads a shopping list (`pyproject.toml`) and a receipt from the last
time the list was filled (`uv.lock`). The receipt names the exact brand and size of every item,
so your bowls hold exactly what every other learner's bowls hold. uv puts them on your own shelf
in the repository (`.venv/`), so they never mix with another project's ingredients. Second, the
stove. Ollama is a small server that runs an AI model on your own computer. You light it once,
and every lesson can cook on it for free, without sending data anywhere. Third, an optional
locked drawer. `.env` holds the keys to paid cloud models, stays on your machine, and is never
added to Git.

The analogy breaks down in one useful way. A kitchen shelf is a physical place you can only
stand in front of one at a time, but you can use any number of virtual environments at once:
each command picks one by path. And unlike real ingredients, nothing here is consumed. Running
`uv sync` again on a correct environment changes nothing.

## Where You've Seen This

Teams building GenAI products usually develop against a local model and a few cloud models at
once. Local models cost nothing per request, work offline, and keep sensitive data on the
laptop. Cloud models are stronger and are what production often uses. Being able to switch with
one configuration value, without code changes, is a common requirement, and Module 04 builds it.

## How It Actually Works

### The problem: "it works on my machine"

A lesson that runs on the author's laptop can fail on yours for three separate reasons. Your
shell may find a different `python` than the one you think it runs. Your installed libraries may
be different versions, so a function the lesson calls has moved or changed. Or a service the
lesson needs (here, the model server) may not be running. Each part of the setup below removes
one of these causes, and each one is built from a small, inspectable mechanism.

### What gets installed where

```mermaid
flowchart TB
    subgraph Machine[Your machine]
        UV[uv] -->|downloads| PY[Python 3.12 toolchain]
        UV -->|creates| VENV[.venv/ in the repo]
        VENV --> PKGS[packages pinned by uv.lock]
        OLL[Ollama server :11434] --> MODEL[(model weights, about 2 GB)]
    end
    LESSON[lesson main.py] -->|uv run| VENV
    LESSON -->|HTTP| OLL
    LESSON -.optional, via .env keys.-> CLOUD[(OpenAI / Anthropic APIs)]
```

*What to notice:* Python packages live inside the repo's `.venv/`. Model weights live in
Ollama's own store and are shared by every project on your machine.

### How your shell finds a program: `PATH`

When you type `uv`, the shell does not search your whole disk. It reads the **environment
variable** `PATH`, a string of directories separated by `:` (`;` on Windows), and tries each
directory in order. The first directory that contains an executable file named `uv` wins.
An environment variable is a named string that every process inherits from the process that
started it; your terminal passes its variables to every command you run.

Worked example. Suppose `PATH=/home/ana/.local/bin:/usr/local/bin:/usr/bin` and you type `uv`:

| Try | Path checked | Exists? | Result |
|---|---|---|---|
| 1 | `/home/ana/.local/bin/uv` | yes | run it, stop searching |
| 2 | `/usr/local/bin/uv` | not checked | |
| 3 | `/usr/bin/uv` | not checked | |

If you type `ollama` and none of the three directories has it, the shell prints
`command not found`. `shutil.which("ollama")` in `main.py` runs the same search and returns the
full path or `None`, which is how Step 2 of the output decides between `found` and `MISSING`.

This also explains the most common install surprise. The uv installer puts `uv` in a directory
such as `~/.local/bin` and adds that directory to `PATH` in your shell's startup file. A startup
file runs only when a shell starts, so the terminal you already had open still has the old
`PATH`. Opening a new terminal fixes it.

### Step 1: install uv

| OS | Command |
|---|---|
| macOS / Linux | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |

Open a new terminal and check it with `uv --version`.

### What a virtual environment physically is

When Python runs `import pydantic`, it searches a list of directories called `sys.path`. One of
them is a **site-packages** directory, where installed libraries live. If every project shared
one site-packages, upgrading a library for project A would silently change project B.

A **virtual environment** solves this with a plain folder, `.venv/`, containing:

- `pyvenv.cfg`, a short text file with lines such as `home = <folder of the base Python>`,
  `include-system-site-packages = false`, and the Python version.
- `bin/python` (`Scripts\python.exe` on Windows), a link to or small launcher for a real Python
  3.12 interpreter that uv downloaded.
- `lib/python3.12/site-packages/`, this project's own installed libraries.

When the interpreter starts, it looks for `pyvenv.cfg` next to (or one level above) its own
executable. If it finds one, it sets `sys.prefix` to `.venv/` and puts `.venv`'s
site-packages on `sys.path` instead of the global one. Nothing else is special: there is no
background process, no container, and no copy of the operating system. `main.py` uses exactly
this fact when it prints `inside project .venv?`: it checks whether `sys.prefix` ends in
`.venv`. "Activating" an environment only puts `.venv/bin` first on `PATH`, so that `python`
finds this interpreter first. `uv run` does the equivalent for a single command, which is why
you never need to activate anything in this course.

### Manifest, lockfile, and dependency resolution

`pyproject.toml` is the **manifest**: it lists the libraries the project uses directly, with
version ranges. For example `"pydantic-settings>=2.6,<3"` means "any 2.x release from 2.6 on".
Ranges let the project accept bug-fix releases. But two people installing from ranges on
different days can get different versions.

**Dependency resolution** is the search for one exact version of every package, including the
packages your packages need (**transitive dependencies**), such that every stated range is
satisfied at once. Worked example, simplified from this repository:

| Requirement | Comes from | Allowed versions |
|---|---|---|
| `pydantic-settings >=2.6,<3` | `pyproject.toml` | 2.6 up to, not including, 3.0 |
| `pydantic >=2.10,<3` | `pyproject.toml` | 2.10 up to 3.0 |
| `pydantic` (some range) | inside `pydantic-settings`' own metadata | must overlap the line above |
| `python-dotenv` | both `pyproject.toml` and `pydantic-settings` | must satisfy both |

The resolver starts from the newest candidate of each package, checks every constraint that
candidate brings in, and backs off to an older candidate when two constraints conflict. If no
combination satisfies everything, resolution fails with a message naming the conflicting
requirements, before anything is installed.

The **lockfile** `uv.lock` records the answer. Each entry has the exact version, where it came
from, which packages it depends on, and a **hash** (a fingerprint of the file's bytes) for each
downloadable file. Trimmed from this repository's `uv.lock`, with the long URLs and hashes
replaced by `...`:

```text
[[package]]
name = "pydantic-settings"
version = "2.16.4"
source = { registry = "..." }
dependencies = [
    { name = "pydantic" },
    { name = "python-dotenv" },
    { name = "typing-extensions" },
    { name = "typing-inspection" },
]
wheels = [{ url = "...", hash = "sha256:...", size = 85055 }]
```

The hash is checked after download, so a tampered or corrupted file is rejected. The lockfile
also stores platform-specific answers: it holds two `torch` entries, `2.15.0` for macOS and
`2.15.0+cpu` from the CPU-only index for other systems, each guarded by a `sys_platform`
**marker** (a condition evaluated on the installing machine).

### Step 2: get the code and the environment

```bash
git clone https://github.com/Jeet1922/genai-zero-to-agents.git
cd genai-zero-to-agents
uv sync
```

`uv sync` reads `.python-version` (3.12), downloads that Python if you don't have it, creates
`.venv/`, and installs the core packages and the `dev` tools at the versions pinned in `uv.lock`.
Step by step, it:

1. Finds a Python matching `.python-version` and `requires-python`, downloading one if needed.
2. Creates `.venv/` with that interpreter, if it does not exist yet.
3. Checks that `uv.lock` still agrees with `pyproject.toml`. If you edited the manifest, it
   re-resolves and updates the lockfile first.
4. Computes the target set: the core dependencies, the `dev` group, and any `--group` you asked for.
5. Compares the target set with what is already in `.venv/`, then downloads (or reuses from its
   global cache) and installs only the missing or wrong versions.
6. Removes packages that are not in the target set, unless you pass `--inexact`.
7. Installs the project itself in **editable** mode, so `common/` is importable and your edits
   take effect without reinstalling.

Because step 5 compares before it acts, a second `uv sync` on a correct environment does
nothing. That property is called **idempotence**, and it is the same property you want from a
database migration tool or an infrastructure deployment.

**Dependency groups.** Heavy libraries are split into groups so you download them only when a
module needs them. For example, PyTorch is in `ml` and is not installed until Module 02.

```bash
uv sync --inexact --group python    # what `make setup MODULE=01` runs
```

`--inexact` keeps packages you already installed for earlier modules. Without it, `uv sync`
removes anything that is not in the requested groups.

**`uv run`** runs a command inside `.venv/` without activating it:
`uv run python modules/.../main.py`, `uv run pytest`. Before running, it performs a quick sync
check, so the environment is up to date with the lockfile.

### What Ollama is: a model server

A language model, for our purposes here, is a large file of numbers called **weights** plus
code that turns input text into output text using them (Module 03 explains how). Loading the
weights into memory takes seconds, so you do not want every script to load its own copy.
**Ollama** is a local **model server**: a background process that downloads weights, keeps a
model loaded in memory, and answers HTTP requests on port 11434. Your lesson code is an ordinary
HTTP client. Architecturally, this is the same as running a local database server: many clients,
one process holding the expensive state.

A few mechanics are worth knowing:

- `ollama pull qwen2.5:3b` downloads the weights into Ollama's own store (under your home
  folder), shared by all projects. The part after the colon is a **tag** naming the variant.
- The first request for a model loads it into RAM (or GPU memory), so the first answer is slow.
  Ollama unloads an idle model after a few minutes to free memory. `ollama ps` shows what is
  loaded; `ollama list` shows what is downloaded.
- Ollama stores weights in a compressed form called **quantization**: each number is stored in
  about 4 bits instead of 16 or 32. Module 13 explains the accuracy cost.

Worked example: why "3B" means "about 2 GB". The model has about 3 billion weights. At 4 bits
each, that is 3,000,000,000 × 4 ÷ 8 = 1,500,000,000 bytes, or 1.5 GB. File metadata, some
weights kept at higher precision, and runtime buffers push the download to about 2 GB and the
RAM needed while running to about 4 GB. The same model at 16 bits per weight would need
3,000,000,000 × 16 ÷ 8 = 6,000,000,000 bytes, or 6 GB, before any overhead.

### Step 3: install Ollama and a model

Download Ollama from [ollama.com/download](https://ollama.com/download) for macOS or Windows.
On Linux, run `curl -fsSL https://ollama.com/install.sh | sh`. The desktop app starts the
server for you; on Linux, run `ollama serve` if it is not running as a service. Then:

```bash
ollama pull qwen2.5:3b       # the course default chat model, about 2 GB
ollama run qwen2.5:3b "Say hello in five words."
```

A 3-billion-parameter model is a deliberate choice. It runs on a laptop CPU at a usable speed,
needs about 4 GB of RAM, and supports tool calling, which Modules 07 to 11 rely on. It is far
weaker than frontier cloud models. Lessons point out where that shows, and you can switch to a
cloud model to compare.

| Your RAM | Suggested model |
|---|---|
| 8 GB | `qwen2.5:1.5b` (set `GENAI_OLLAMA_MODEL=qwen2.5:1.5b`) |
| 16 GB | `qwen2.5:3b` (default) |
| 32 GB or more, or a GPU | `qwen2.5:7b` |

### Configuration: environment variables, `.env`, and precedence

`common/config.py` defines a `Settings` class with pydantic-settings. Each field has a default
and can be overridden. Field `provider` is read from the variable `GENAI_PROVIDER`, because the
class sets the **prefix** `GENAI_`. API keys are the exception: they use the names the provider
libraries already expect, `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`.

A `.env` file is a plain text file of `KEY=value` lines. It is a local convenience, not a part
of the operating system: a library reads it and treats its lines as extra settings. When the
same setting appears in several places, pydantic-settings uses this **precedence** (first match
wins):

1. Values passed directly in code, for example `Settings(provider="fake")`.
2. Real environment variables of the running process.
3. Lines in `.env`.
4. The default written in the class.

Worked example. `.env` contains `GENAI_PROVIDER=openai` and `GENAI_OLLAMA_MODEL=qwen2.5:1.5b`.
You run `GENAI_PROVIDER=ollama uv run python ...`, which sets a real environment variable for
that one command.

| Setting | In code | Real env | `.env` | Default | Result |
|---|---|---|---|---|---|
| provider | | `ollama` | `openai` | `ollama` | `ollama` (real env beats `.env`) |
| ollama_model | | | `qwen2.5:1.5b` | `qwen2.5:3b` | `qwen2.5:1.5b` (`.env` beats default) |
| request_timeout_s | | | | `120.0` | `120.0` |

The doctor in 00.03 follows the same rule ("real env wins"). The test suite relies on rule 2:
an autouse fixture sets the real variable `GENAI_PROVIDER=fake`, which beats anything in your
`.env`, so tests can never reach a paid API by accident.

### Step 4 (optional): cloud providers

```bash
cp .env.example .env
```

Then edit `.env`: set `GENAI_PROVIDER=openai` and `OPENAI_API_KEY=...`, or the Anthropic
equivalents. `.env` is in `.gitignore`. Never paste a key into code, a notebook, or a commit.
Every variable is documented in `.env.example`.

### Step 5: editor

Any editor works. If yours supports the Python language server, point it at `.venv/bin/python`
(`.venv\Scripts\python.exe` on Windows) to get completion and type checking from the project's
packages. Install the ruff extension if one exists for your editor; the course uses ruff for
linting and formatting.

### Why it is designed this way

- **One tool instead of several.** Python can be set up with separate tools for installing
  interpreters, creating environments, and installing packages. Each works, but every extra tool
  is another version to match and another error message to decode. uv does all three, and its
  resolver and global download cache make a repeat `uv sync` take seconds.
- **A committed lockfile instead of ranges only.** Ranges alone mean two learners can get
  different versions and different results. Exact pins without ranges in the manifest make
  upgrades painful. Ranges in the manifest plus a committed lockfile give both: reproducible
  installs today, and a single `uv lock --upgrade` when the course is updated.
- **A local model by default instead of a cloud default.** A cloud default would require a
  credit card before the first lesson and would send your data to a third party. The local model
  is weaker, so lessons that need more capability say so and let you switch with one setting.
- **Config in the environment instead of in code.** The same code runs in tests, on your laptop,
  and in a container, with only the environment changing. This is the twelve-factor rule.

### Failure modes and limits

- **The wrong interpreter.** `python` on `PATH` is not `.venv/bin/python`. Symptom:
  `ModuleNotFoundError: No module named 'common'`. Fix: use `uv run`.
- **A stale lockfile.** Someone edited `pyproject.toml` but did not commit the updated `uv.lock`.
  `uv sync --locked` fails loudly in that case instead of silently re-resolving, which makes it
  a useful check before you commit.
- **Not enough memory for the model.** Answers become very slow or the server reports an
  out-of-memory error. Use the smaller model from the table.
- **A secret in the wrong place.** A key set in your shell profile leaks into every program you
  start. Keep keys in `.env`, which only this project's settings read.
- **Limits of isolation.** A virtual environment isolates Python packages only. System libraries,
  GPU drivers, and Ollama itself are shared by the whole machine. Containers (Module 14) isolate
  those as well.

### Check your understanding

1. You installed uv, but `uv --version` in the same terminal prints `command not found`. Why?

   <details><summary>Answer</summary>

   The installer added its directory to `PATH` in your shell's startup file, which only runs
   when a new shell starts. The current shell still has the old `PATH`. Open a new terminal.

   </details>

2. What actually changes when Python starts from `.venv/bin/python` instead of the system interpreter?

   <details><summary>Answer</summary>

   It finds `pyvenv.cfg`, sets `sys.prefix` to `.venv/`, and uses `.venv`'s site-packages on
   `sys.path`. Imports then find the project's pinned libraries. No other process or isolation
   is involved.

   </details>

3. `.env` has `GENAI_OLLAMA_MODEL=qwen2.5:7b` and your shell has `export GENAI_OLLAMA_MODEL=qwen2.5:1.5b`. Which model do lessons use?

   <details><summary>Answer</summary>

   `qwen2.5:1.5b`. A real environment variable beats a `.env` line.

   </details>

4. Roughly how much disk would a 7-billion-weight model need at 4 bits per weight, before overhead?

   <details><summary>Answer</summary>

   7,000,000,000 × 4 ÷ 8 = 3,500,000,000 bytes, about 3.5 GB, plus some overhead.

   </details>

5. Why does running `uv sync` twice in a row do nothing the second time?

   <details><summary>Answer</summary>

   `uv sync` compares the target set from the lockfile with what is installed and only changes
   the difference. After the first run there is no difference, so the operation is idempotent.

   </details>

## Code Walkthrough

`main.py` checks what is already set up. It uses only the standard library, so it runs before
`uv sync` has installed anything.

**Finding tools.** `shutil.which("ollama")` searches `PATH` the same way your shell does and
returns the full path, or `None`.

**Per-OS commands.** `INSTALL` is a nested `dict` keyed by tool and then by
`platform.system()` (`"Darwin"`, `"Linux"`, or `"Windows"`). `dict.get(key, default)` falls
back to the Linux command on other systems.

**Never printing secrets.** `describe_value` prints only `set (hidden)` or `empty` for any key
whose name contains KEY, TOKEN, SECRET, or PASSWORD:

```python
if any(word in key.upper() for word in SECRET_WORDS):
    return "set (hidden)" if value else "empty"
```

`any(...)` with a generator expression stops at the first match (generators are covered in
01.02).

## Run It

```bash
uv run python modules/00-orientation/02-environment-setup/main.py
```

Output (captured in CI on Linux, where Ollama is not installed):

```text
========================================================================
00.02 Environment setup
========================================================================

[Step 1] Detect the operating system and Python
------------------------------------------------------------------------
  operating system             Linux (x86_64)
  python running this file     3.12.16
  python executable            /home/runner/work/genai-zero-to-agents/genai-zero-to-agents/.venv/bin/python
  inside project .venv?        True

[Step 2] Look for course tools on PATH
------------------------------------------------------------------------
  tool    needed          status
  ------  --------------  -------
  uv      required        found
  git     required        found
  ollama  from Module 04  MISSING
  docker  optional        found

[Step 3] Install commands for missing tools
------------------------------------------------------------------------
  ollama                       curl -fsSL https://ollama.com/install.sh | sh

[Step 4] Read your optional .env (secret values are never printed)
------------------------------------------------------------------------
  No .env file: the course uses the free local defaults.
  To customise: cp .env.example .env

[Step 5] Next commands
------------------------------------------------------------------------
  uv sync                     # create .venv with Python 3.12 and core packages
  ollama pull qwen2.5:3b      # about 2 GB; needed from Module 04
  make doctor                 # full environment check (lesson 00.03)
```

## Experiment

1. Run the file with your system Python (`python3 modules/00-orientation/02-environment-setup/main.py`). What does `inside project .venv?` say, and why does the script still work? (Hint: look at its imports.)
2. Create a `.env` with `OPENAI_API_KEY=sk-test` and `GENAI_PROVIDER=openai`, then run the script. Which values are shown and which are hidden?
3. Run `uv tree --depth 1`. Which packages are direct dependencies, and which group does each come from?
4. Run `ollama ps` while a model is answering a prompt, and note the memory it uses. Compare with `ollama list`.

## Exercises

Open `exercises.py`.

1. **Easy:** `mask_secret`: hide everything but the last four characters of a key.
2. **Medium:** `parse_env_line`: handle `export`, quotes, and trailing comments.
3. **Hard:** `load_env_text`: later lines win, and `${NAME}` is expanded from earlier keys or the environment.

```bash
uv run pytest modules/00-orientation/02-environment-setup --target=exercises
```

## Common Pitfalls

- **`uv: command not found` right after installing.** The installer changed your shell profile. Open a new terminal.
- **Two Pythons.** `python --version` shows 3.11 but the course wants 3.12. That's expected. Always run through `uv run`, which uses `.venv/`.
- **Ollama "connection refused".** The server isn't running. Open the Ollama app, or run `ollama serve` in another terminal.
- **The model download stalls.** Pulls resume, so run `ollama pull` again.
- **A committed `.env`.** If a key ever reaches Git history, revoke it in the provider's dashboard. Deleting the file in a later commit doesn't remove it from history.

## Industry Reality Check

- **Established:** lockfiles, isolated environments, and config in environment variables are standard practice, and uv has become a common choice for Python projects.
- **Emerging:** running capable models locally. Small open models improve every few months, but for hard reasoning they still trail cloud models by a wide margin.
- **Likely hype:** "local models are as good as GPT-class models" for every task. They're good enough for learning and for many narrow production tasks. Measure on your own task before you decide (Module 12).

## Key Takeaways

- `uv sync` creates `.venv/` with Python 3.12 and the exact versions in `uv.lock`.
- Dependency groups keep downloads small. Add `--inexact` so earlier groups stay installed.
- Ollama serves local models at `http://localhost:11434`. The default model is `qwen2.5:3b`.
- Cloud keys go in `.env`, which Git ignores, and never in code.
- Run everything with `uv run` from the repository root.

## Go Deeper

- 🛠 **uv documentation: Projects**, Astral (Beginner). Explains `pyproject.toml`, `uv.lock`, `uv sync`, and dependency groups in depth. [docs.astral.sh](https://docs.astral.sh/uv/concepts/projects/)
- 🛠 **Ollama README**, Ollama (Beginner). Install options, the model library, and the CLI commands used in this lesson. [github.com](https://github.com/ollama/ollama/blob/main/README.md)
- 📄 **The Twelve-Factor App: Config**, Adam Wiggins (Beginner). The short argument for keeping config in the environment, which `.env` and `common/config.py` follow. [12factor.net](https://12factor.net/config)
- 🛠 **venv: Creation of virtual environments**, Python documentation (Intermediate). What a virtual environment actually contains, which helps when tools behave strangely. [docs.python.org](https://docs.python.org/3.12/library/venv.html)

## Next

[00.03 — Verifying Your Setup](../03-verifying-setup/README.md)
