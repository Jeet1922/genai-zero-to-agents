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

Learning AI engineering is like learning to cook in a professional kitchen. A new cook does not
start by running the grill on a Friday night. They start with knives, because every later task
depends on cutting quickly and safely. Here the knives are Python (Module 01): you will use its
data structures, decorators, and async features in every lesson that follows.

Next the cook learns why heat changes food: why a sauce splits, why meat rests. That is the
theory that lets them fix a dish nobody taught them. In this course that layer is Modules 02 and
03, which explain how models learn and how a language model produces text. After that come the
classic recipes: calling a model (04), retrieving documents (05 and 06), and letting a model use
tools (07). Only then does the cook run a station during dinner service, where many recipes run
at once and things go wrong under pressure. That is agents, multi-agent systems, protocols, and
production (08 to 15).

Kitchens also taste as they go. A cook checks the seasoning after every step, not only when the
plate reaches the customer. Each lesson here has the same habit built in: you run `main.py`,
compare the output with the README, and run the tests before you move on.

The analogy breaks down in two places. First, a kitchen apprenticeship is strictly linear, but
this course is a dependency graph: some modules (for example MCP, Module 10) only need tools
(07), so you can jump to them early. Second, classic recipes barely change, while AI tooling
changes every few months. That is why the course teaches the mechanism under each tool, so the
knowledge survives the next library release.

## Where You've Seen This

Most engineering teams that ship GenAI features follow the same progression. A support team
starts with a single LLM call that drafts replies. Next it adds retrieval so answers cite the
help center, then tools so the assistant can look up an order, then an agent that decides which
tools to use. Each step depends on the previous one working reliably. The modules here follow
the same order.

## How It Actually Works

### The problem: GenAI knowledge has hidden prerequisites

Suppose you skip straight to agents. An agent framework hides a loop: call the model, parse a
tool request, run the tool, append the result to the conversation, call the model again. When
the agent misbehaves, the cause is almost always one layer down. The conversation list was
mutated by a helper (Module 01), the model was asked for JSON it could not produce reliably
(Module 04), or the retrieved documents were wrong (Module 06). Without those layers you can
only change prompts and hope. The course is ordered so that every layer you depend on has
already been taken apart once.

### The learning path is a dependency graph

A **dependency graph** is a set of items plus arrows saying "this needs that first". You already
use one every day: a build tool orders compile steps from it, and a package manager installs
libraries in an order that respects it. Any order that visits every item after all of its
prerequisites is called a **topological order**. The module numbers 00 to 15 are one
topological order of the graph below, but not the only one.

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

Reading the graph gives you two practical rules. You may reorder modules as long as every arrow
still points forward in your plan. For example, 00, 01, 02, 03, 04, 07, 10 is a valid order for
someone whose job needs MCP soon. And if a lesson feels confusing, follow its arrows backwards:
the gap is usually in a module it depends on.

### Time estimates and how the plan is computed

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
`main.py` reads it from there. Keeping one source of truth and deriving everything else from it
is the same rule you follow for configuration or database schemas: two copies of a number
eventually disagree.

`main.py` turns the total into a plan with two formulas:

- weeks = ⌈ total hours ÷ hours per week ⌉. The symbol ⌈x⌉ means **ceiling**: the smallest whole
  number that is at least x. You cannot finish in 18.67 weeks; the last partial week still counts.
- months = weeks ÷ 4.33, because a year of 52 weeks divided by 12 months is about 4.33 weeks per month.

**Worked example by hand** (the default `HOURS_PER_WEEK = 6`):

| Step | Calculation | Result |
|---|---|---|
| Sum the table | 1 + 10 + 8 + 10 + 7 + 5 + 10 + 4 + 9 + 5 + 7 + 6 + 6 + 5 + 7 + 12 | 112 hours |
| Divide by pace | 112 ÷ 6 | 18.67 |
| Round up | ⌈18.67⌉ | 19 weeks |
| Convert | 19 ÷ 4.33 | 4.39, printed as 4.4 months |

These match the "Run It" output: `weeks to finish 19` and `months 4.4`. At 3 hours a week the
same formula gives ⌈112 ÷ 3⌉ = ⌈37.33⌉ = 38 weeks; at 15 hours it gives ⌈7.47⌉ = 8 weeks. The
relationship is inverse, not linear: doubling your hours roughly halves the weeks.

Exercise 3 applies the same idea per module with a **running total** (the sum so far). For
modules of 1, 10, and 8 hours at 6 hours a week, the running totals are 1, 11, and 19, so the
modules finish in weeks ⌈1 ÷ 6⌉ = 1, ⌈11 ÷ 6⌉ = 2, and ⌈19 ÷ 6⌉ = 4.

### How `main.py` reads the table: a regular expression, traced

A **regular expression** (regex) is a small pattern language for matching text. The pattern in
`main.py` is:

```python
ROW = re.compile(r"^\|\s*(\d{2})\s*\|\s*([^|]+?)\s*\|[^|]*\|\s*([\d.]+)\s*h\s*\|")
```

Each piece, left to right:

| Piece | Meaning |
|---|---|
| `^\|` | the line starts with a literal pipe character (the backslash makes it literal) |
| `\s*` | zero or more whitespace characters |
| `(\d{2})` | group 1: exactly two digits, the module number |
| `([^\|]+?)` | group 2: one or more characters that are not a pipe, as few as possible (`+?` is "lazy") |
| `[^\|]*\|` | skip the whole "What you build" column |
| `([\d.]+)\s*h` | group 3: digits and dots, followed by `h`, the hours |

Traced on the real row for Module 01:

```text
| 01 | [Python for Experienced Developers](modules/01-python-for-developers/README.md) | A ticket-processing toolkit: ... | 10 h | Local | Available |
```

Group 1 is `01`. Group 2 is the whole link, `[Python for ...](modules/...)`. The skip consumes
the toolkit description. Group 3 is `10`. A second regex, `LINK`, then replaces `[text](target)`
with just `text`, so the title becomes `Python for Experienced Developers`. Header rows such as
`| # | Module | ...` do not match, because `#` is not two digits. That is how the pattern skips
them without any special-case code.

### Anatomy of a lesson

| File | Purpose |
|---|---|
| `README.md` | The lesson, always in the same order: plain-English idea, real example, deep dive, code walkthrough, run it, experiments, exercises, pitfalls, reality check, takeaways, references |
| `main.py` | The runnable example, with labeled step-by-step output |
| `exercises.py` | Functions with `TODO`s, easy to hard |
| `solutions/exercises.py` | Reference answers |
| `test_lesson.py` | Tests for `main.py` and the exercises; they run offline with a fake model |

### How tests find lesson code without imports

In Python, a **module** is one `.py` file, and a **package** is a folder of modules that can be
imported with `import name`. A name in an `import` statement must be a valid **identifier**:
letters, digits, and underscores, not starting with a digit. `01-how-to-use-this-course` breaks
both rules, so `import` cannot reach it.

The root `conftest.py` (a file pytest loads automatically to share **fixtures**, which are
reusable setup functions injected into tests by parameter name) solves this with three steps
from `importlib.util`:

1. `spec_from_file_location(name, path)` builds a **module spec**: a small record saying "a module
   called `name` can be loaded from this path".
2. `module_from_spec(spec)` creates an empty module object.
3. `spec.loader.exec_module(module)` runs the file's code inside that object, so its functions
   become attributes.

The unique `name` is built from a hash of the file path, so the many files called
`test_lesson.py` or `main.py` across the course never overwrite each other in `sys.modules`,
Python's cache of loaded modules. The `exercises` fixture uses the same mechanism and picks
`solutions/exercises.py` or your `exercises.py` based on `--target`.

### How lessons stay runnable offline

Lessons from Module 04 on call models through `common.llm.get_provider()`. Tests swap in
`FakeLLM`, which returns scripted answers, so tests need no network, model, or API key. This is
ordinary dependency injection: the code depends on an interface, and tests inject a test double.
An **autouse fixture** (one that runs for every test without being requested) sets
`GENAI_PROVIDER=fake` before each test, so a forgotten setting can never make the test suite
call a paid API.

### How to study

1. Read the README up to "Code Walkthrough".
2. Run `main.py` and compare the output with "Run It".
3. Do at least two "Experiment" prompts. Change the code and predict the result before you run it.
4. Do the exercises and check them with `--target=exercises`.
5. Read one "Go Deeper" resource before moving on.

Predicting before running matters more than it looks. A wrong prediction shows you exactly which
part of your mental model is off, which a passive read never does.

### Limits of the plan

The hour estimates assume you run every example and do the exercises, but not every Go Deeper
resource. Modules 02 and 03 can take longer for people with no statistics background. Downloads
(models, PyTorch) add wall-clock time that is not study time. Treat the weeks figure as a budget
to adjust after Module 01, not as a promise.

### Check your understanding

1. Can you take Module 10 (MCP) before Modules 05 and 06?

   <details><summary>Answer</summary>

   Yes. In the dependency graph, 10 depends only on 07, which depends on 04. Retrieval (05, 06)
   is not on that path, so any order that keeps 04 → 07 → 10 is valid.

   </details>

2. At 4 hours a week, how many weeks does the 112-hour course take?

   <details><summary>Answer</summary>

   112 ÷ 4 = 28 exactly, and the ceiling of a whole number is itself, so 28 weeks.

   </details>

3. Why does the regex not match the table's header row?

   <details><summary>Answer</summary>

   Group 1 requires exactly two digits right after the first pipe. The header row has `#`
   there, so the match fails at that point and the row is skipped.

   </details>

4. Why can't a test simply write `import main` to load a lesson's `main.py`?

   <details><summary>Answer</summary>

   The lesson folder is not an importable package (its name starts with digits and contains
   hyphens), and every lesson has a `main.py`, so a plain `import main` would either fail or
   load whichever `main.py` happens to come first on the import path. The `lesson` fixture
   loads the file by its exact path under a unique name instead.

   </details>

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
