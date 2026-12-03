---
inclusion: always
---

# Repository Structure and Lesson Template

## Layout

```
genai-zero-to-agents/
├── README.md                    # Pitch, learning-path diagram, quickstart, module table, badges
├── CONTRIBUTING.md
├── LICENSE                      # MIT for code; content license (CC BY 4.0) noted in README
├── pyproject.toml               # Single uv project; dependency groups per module
├── uv.lock                      # Committed lockfile
├── .python-version              # 3.12
├── .env.example                 # All optional keys, documented; never real keys
├── .gitignore
├── Makefile                     # setup, doctor, test, lint, run-lesson LESSON=..., clean
├── .github/workflows/ci.yml     # ruff + mypy + pytest on every push/PR
├── .kiro/steering/              # product.md, tech.md, structure.md, content-quality.md
├── .kiro/specs/genai-course/    # requirements.md, design.md, tasks.md
├── common/
│   ├── __init__.py
│   ├── llm/                     # base.py (Protocols, message types), ollama_provider.py,
│   │                            # openai_provider.py, anthropic_provider.py, fake.py,
│   │                            # structured.py, embeddings.py, factory.py
│   ├── tests/                   # unit tests for common/
│   ├── config.py                # Settings via pydantic-settings
│   ├── errors.py                # SetupError and friendly-exit helper
│   └── utils.py                 # step(), console output helpers, timing
├── conftest.py                  # Shared fixtures (fake_llm, tmp data dirs), --target option
├── data/                        # Small, redistributable sample datasets and documents (+ LICENSES.md)
├── docs/
│   ├── learning-path.md
│   ├── glossary.md
│   ├── python-quick-reference.md
│   ├── troubleshooting.md
│   └── resources.md
├── modules/
│   ├── 00-orientation/
│   │   ├── README.md            # Module overview, objectives, lesson table, time estimate
│   │   ├── 01-how-to-use-this-course/
│   │   ├── 02-environment-setup/
│   │   └── 03-verifying-setup/
│   ├── 01-python-for-developers/
│   │   ├── README.md
│   │   └── 01-pythons-mental-model/
│   │       ├── README.md        # The lesson (template below)
│   │       ├── main.py          # Primary runnable example
│   │       ├── exercises.py     # Exercises with TODOs
│   │       ├── solutions/
│   │       │   └── exercises.py # Reference solutions (same function names)
│   │       └── test_lesson.py   # Smoke tests + exercise checks
│   └── ... through 15-capstone/
└── scripts/
    ├── doctor.py                # Environment checker
    ├── check_links.py           # Validates all links in Markdown
    ├── check_structure.py       # Lesson files and README template
    ├── check_language_mentions.py
    ├── run_lessons.py           # Executes main.py files (used by CI)
    └── tests/
```

## Naming rules

- Folders: lowercase kebab-case with a two-digit numeric prefix (`06-rag/01-rag-from-scratch/`).
- Lesson IDs in prose: `MM.LL` (e.g. `06.01`).
- Because folder names start with digits and contain hyphens, lesson code is **not** imported as
  packages. `test_lesson.py` imports its siblings via the `lesson_module` fixture in the root
  `conftest.py` (loads a file by path with `importlib.util`). pytest runs with
  `--import-mode=importlib` so identically named `test_lesson.py` files do not collide.
- Shared code lives in `common/` and is imported as `from common.llm import get_provider`.
  Lessons must not import from other lessons; promote shared code to `common/` instead.

## Module folder names

```
00-orientation            08-ai-agents
01-python-for-developers  09-multi-agent-systems
02-ai-foundations         10-model-context-protocol
03-language-models        11-agent-to-agent-protocol
04-llm-apis               12-evaluation-observability-safety
05-embeddings-vector-search 13-customizing-models
06-rag                    14-production-genai
07-tool-use               15-capstone
```

## Lesson README template (mandatory, every heading in this order)

```markdown
# <Module>.<Lesson> — <Title>
> Prerequisites: <links to earlier lessons> | Time: <estimate> | Requires: <local/cloud/GPU>
> Library versions: <pinned versions used>

## Learning Objectives            (3–5 measurable outcomes: "You will be able to…")
## Connecting to What You Know    (a general software engineering concept or an earlier lesson)
## The Big Idea (Plain English)   (layman analogy, no jargon)
## Where You've Seen This         (real-world product/business example)
## How It Actually Works          (technical deep dive; Mermaid diagrams; math explained)
## Code Walkthrough               (main.py section by section; key snippets only)
## Run It                         (exact commands + expected output sample)
## Experiment                     (3–5 "change X and observe Y" prompts)
## Exercises                      (graded easy → hard; point to exercises.py)
## Common Pitfalls                (real mistakes and how to spot them)
## Industry Reality Check         (established vs. emerging vs. hype; may live at module level)
## Key Takeaways                  (5 bullets max)
## Go Deeper                      (2–5 curated references, see content-quality.md)
## Next                           (link to next lesson)
```

`scripts/check_structure.py` (run in CI) verifies every lesson folder has the five required files
and that its README contains every heading above, in order.

## Module README contents

Overview, learning objectives, lesson table (ID, title, what you build, time, local/cloud/GPU),
total time estimate, dependency group to install, and the module-level Industry Reality Check.
