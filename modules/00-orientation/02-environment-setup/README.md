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

Before cooking you set up your station: knives sharpened, ingredients measured, stove on. Here
the station has three parts. uv brings the right Python and libraries. Ollama runs an AI model on
your own computer, which keeps it free and private. An optional `.env` file holds keys for paid
cloud models, kept on your machine and never shared.

## Where You've Seen This

Teams building GenAI products usually develop against a local model and a few cloud models at
once. Local models cost nothing per request, work offline, and keep sensitive data on the
laptop. Cloud models are stronger and are what production often uses. Being able to switch with
one configuration value, without code changes, is a common requirement, and Module 04 builds it.

## How It Actually Works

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

### Step 1: install uv

| OS | Command |
|---|---|
| macOS / Linux | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |

Open a new terminal and check it with `uv --version`.

### Step 2: get the code and the environment

```bash
git clone https://github.com/Jeet1922/genai-zero-to-agents.git
cd genai-zero-to-agents
uv sync
```

`uv sync` reads `.python-version` (3.12), downloads that Python if you don't have it, creates
`.venv/`, and installs the core packages and the `dev` tools at the versions pinned in `uv.lock`.

**Dependency groups.** Heavy libraries are split into groups so you download them only when a
module needs them. For example, PyTorch is in `ml` and is not installed until Module 02.

```bash
uv sync --inexact --group python    # what `make setup MODULE=01` runs
```

`--inexact` keeps packages you already installed for earlier modules. Without it, `uv sync`
removes anything that is not in the requested groups.

**`uv run`** runs a command inside `.venv/` without activating it:
`uv run python modules/.../main.py`, `uv run pytest`.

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
