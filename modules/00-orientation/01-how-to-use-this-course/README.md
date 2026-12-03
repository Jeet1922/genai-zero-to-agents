# 00.01 — How to Use This Course
> Prerequisites: none | Time: 20 min | Requires: local
> Library versions: Python 3.12 standard library only

## Learning Objectives

You will be able to:

1. Describe the path from Python basics to multi-agent systems, MCP, and A2A, and which modules depend on which.
2. Find the five files in any lesson folder and say what each one is for.
3. Run a lesson's `main.py`, its tests, and your own exercise attempts from the command line.
4. Estimate how long the course will take at your weekly study pace.

## Connecting to What You Know

Treat this repository like a well-run service codebase. `common/` is the shared library,
each lesson is a small runnable app with its own tests, `pyproject.toml` plus `uv.lock` is the
dependency manifest and lockfile, and CI runs lint, type checks, and tests on every push. When you
join a new team you read the README, run the build, and run the tests before touching anything.
This course asks you to do the same thing.

## The Big Idea (Plain English)

Learning AI engineering is like learning to cook in a professional kitchen. First you learn the
knives (Python), then why heat changes food (how models learn), then the classic recipes (calling
models, retrieval, tools), and only then do you run a station during dinner service (agents,
multi-agent systems, production). Skipping ahead works for a while, until something burns and
you don't know why.

## Where You've Seen This

Most engineering teams that ship GenAI features follow the same progression. A support team
starts with a single LLM call that drafts replies. Next it adds retrieval so answers cite the
help center, then tools so the assistant can look up an order, then an agent that decides which
tools to use. Each step depends on the previous one working reliably. The modules here follow
the same order.

## How It Actually Works

### The learning path

```mermaid
flowchart LR
    A[00-01 Python] --> B[02-03 How models work]
    B --> C[04 LLM APIs]
    C --> D[05-06 Retrieval and RAG]
    C --> E[07 Tools]
    D --> F[08-09 Agents and multi-agent]
    E --> F
    E --> G[10 MCP]
    F --> H[11 A2A]
    G --> H
    F --> I[12 Evals and safety]
    I --> J[14 Production]
    B --> K[13 Customizing models]
    H --> L[15 Capstone]
    J --> L
```

*What to notice:* everything flows through Module 04, the provider-neutral LLM interface. MCP
(10) only needs tools (07), so you can take it earlier if your work needs it.

### Time estimates

| Module | Hours | Module | Hours |
|---|---|---|---|
| 00 Orientation | 1 | 08 Agents | 9 |
| 01 Python | 10 | 09 Multi-agent | 5 |
| 02 AI foundations | 8 | 10 MCP | 7 |
| 03 Language models | 10 | 11 A2A | 6 |
| 04 LLM APIs | 7 | 12 Evals, safety | 6 |
| 05 Vector search | 5 | 13 Customizing models | 5 |
| 06 RAG | 10 | 14 Production | 7 |
| 07 Tools | 4 | 15 Capstone | 12 |

The total is about 112 hours. The root README's module table is the source of truth;
`main.py` reads it from there.

### Anatomy of a lesson

| File | Purpose |
|---|---|
| `README.md` | The lesson, always in the same order: plain-English idea, real example, deep dive, code walkthrough, run it, experiments, exercises, pitfalls, reality check, takeaways, references |
| `main.py` | The runnable example, with labeled step-by-step output |
| `exercises.py` | Functions with `TODO`s, easy to hard |
| `solutions/exercises.py` | Reference answers |
| `test_lesson.py` | Tests for `main.py` and the exercises; they run offline with a fake model |

### How lessons stay runnable

Lessons from Module 04 on call models through `common.llm.get_provider()`. Tests swap in
`FakeLLM`, which returns scripted answers, so tests need no network, model, or API key. This is
ordinary dependency injection: the code depends on an interface, and tests inject a test double.

### How to study

1. Read the README up to "Code Walkthrough".
2. Run `main.py` and compare the output with "Run It".
3. Do at least two "Experiment" prompts. Change the code and predict the result before you run it.
4. Do the exercises and check them with `--target=exercises`.
5. Read one "Go Deeper" resource before moving on.

## Code Walkthrough

`main.py` treats the course as data.

**Parsing the module table.** A regular expression pulls the number, title, and hours out of
each Markdown table row in the root README:

```python
ROW = re.compile(r"^\|\s*(\d{2})\s*\|\s*([^|]+?)\s*\|[^|]*\|\s*([\d.]+)\s*h\s*\|")
```

The result is a list of `Module` dataclasses. A `dataclass` is a class whose `__init__`,
`__repr__`, and `__eq__` are generated from its annotated fields (more in 01.04).
`frozen=True` makes instances immutable.

**Scanning the disk.** `Path.glob("[0-9][0-9]-*")` finds folders with a two-digit prefix.
Because every prefix has two digits, plain string sorting gives the right course order.

**Planning.** `math.ceil(total / HOURS_PER_WEEK)` rounds up to whole weeks.

## Run It

```bash
uv run python modules/00-orientation/01-how-to-use-this-course/main.py
```

Output (captured in CI; your "lessons on disk" column grows as the course is built):

```text
========================================================================
00.01 How to use this course
========================================================================

[Step 1] Read the module table from README.md
------------------------------------------------------------------------
  modules in the course        16
  total estimated time         112 hours

[Step 2] Check which modules and lessons are on disk
------------------------------------------------------------------------
  #   module                                    time  lessons on disk
  --  ----------------------------------------  ----  ---------------
  00  Orientation & Environment                 1 h   3
  01  Python for Experienced Developers         10 h  0
  ...
  15  Capstone: Enterprise Knowledge Assistant  12 h  0

[Step 3] Turn 6 study hours per week into a plan
------------------------------------------------------------------------
  weeks to finish              19
  months                       4.4
  start here                   modules/00-orientation/01-how-to-use-this-course

Next: 00.02 sets up Python 3.12, uv, and Ollama on your machine.
```

## Experiment

1. Change `HOURS_PER_WEEK` to `3` and then `15`. How do the weeks change? Is the relationship linear?
2. Run the tests: `uv run pytest modules/00-orientation/01-how-to-use-this-course -v`. Read one test and find the `lesson` fixture in the root `conftest.py`. How does it load `main.py` without an import statement?
3. Break the regular expression (delete `\s*h`) and run the tests again. Which test catches it, and how clear is the failure message?
4. Run your (still empty) exercises: add `--target=exercises` to the pytest command. Every test should fail with `NotImplementedError`.

## Exercises

Open `exercises.py`.

1. **Easy:** `parse_lesson_id("06.01") -> (6, 1)`, with validation.
2. **Medium:** `next_lesson(all_ids, completed)`: the first unfinished lesson in course order.
3. **Hard:** `finish_weeks(hours_by_module, hours_per_week)`: the week in which each module finishes, with hours carrying over between modules.

Check your work:

```bash
uv run pytest modules/00-orientation/01-how-to-use-this-course --target=exercises
```

## Common Pitfalls

- **Running `python main.py` instead of `uv run python ...`.** If you use the system interpreter, imports like `from common import ...` fail, because `common` is installed only in the project's `.venv`. `uv run` uses the right environment.
- **Running from inside a lesson folder.** The commands in this course assume the repository root as the working directory.
- **Skipping Module 01 because "it's just Python".** Later lessons rely on Protocols, Pydantic, generators, and asyncio. Skim it at least.
- **Only reading.** Most of the learning happens in the Experiment and Exercises sections.

## Industry Reality Check

- **Established:** LLM APIs, RAG, tool calling, and evaluation are standard practice in production GenAI work. They take up most of this course.
- **Emerging:** MCP and A2A are young but have broad industry support. Both had major spec revisions in 2026; Modules 10 and 11 note the versions used.
- **Likely hype:** claims that agents remove the need for software engineering. Every capstone milestone is mostly ordinary engineering: validation, tests, retries, observability.

## Key Takeaways

- The course runs from Python to agents and protocols, and each module depends only on earlier ones.
- Every lesson has the same five files, and the README always uses the same section order.
- Tests run offline because lessons depend on an LLM interface, not a concrete provider.
- Run lessons from the repository root with `uv run` or `make run-lesson`.
- At about 6 hours a week, the course takes about 4 to 5 months.

## Go Deeper

- 🎥 **Intro to Large Language Models**, Andrej Karpathy (Beginner). A one-hour overview of what LLMs are and how they are built, as background for the whole course. [youtube.com](https://www.youtube.com/watch?v=zjkBMFhNj_g)
- 📄 **Building Effective Agents**, Anthropic (Beginner). Describes the patterns Modules 08 and 09 build, and argues for starting simple. [anthropic.com](https://www.anthropic.com/engineering/building-effective-agents)
- 📘 **AI Engineering**, Chip Huyen, O'Reilly 2025 (Intermediate). A book-length map of building applications on foundation models; useful alongside Modules 04 to 14. [oreilly.com](https://www.oreilly.com/library/view/ai-engineering/9781098166298/)

## Next

[00.02 — Environment Setup](../02-environment-setup/README.md)
