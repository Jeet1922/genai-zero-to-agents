# Module 00 — Orientation & Environment

Get the course running on your machine, and learn how the repository and its lessons are organized.

**Time:** about 1–1.5 hours, plus download time · **Runs on:** local · **Install:** `make setup` (core packages only)

## Learning objectives

By the end of this module you will be able to:

- Describe the course path and which modules depend on which.
- Set up Python 3.12, uv, Ollama, and a local model, with optional cloud keys in `.env`.
- Run any lesson, its tests, and your own exercise solutions.
- Diagnose your environment with `make doctor`.

## Lessons

| ID | Lesson | What you build | Time | Requires |
|---|---|---|---|---|
| 00.01 | [How to Use This Course](01-how-to-use-this-course/README.md) | A study plan computed from the course's own module table | 20 min | Local |
| 00.02 | [Environment Setup](02-environment-setup/README.md) | A working uv environment, Ollama, and a local model | 30–60 min | Local |
| 00.03 | [Verifying Your Setup](03-verifying-setup/README.md) | A passing `make doctor` and your own environment checks | 20 min | Local |

## Industry Reality Check

- **Established:** reproducible environments (lockfiles, isolated virtual environments) and configuration through environment variables. Skip them and GenAI projects break the same way any project does.
- **Emerging:** local-first AI development. Small open models served by tools like Ollama make it practical to build and test without paying per request. They are good enough to learn the engineering, not to match frontier models on hard tasks.
- **Likely hype:** "no setup required" claims. Hosted notebooks and cloud IDEs help, but production GenAI work still runs in ordinary repositories with ordinary tooling, which is what this course uses.

## Next module

[Module 01 — Python for Experienced Developers](../01-python-for-developers/README.md)
