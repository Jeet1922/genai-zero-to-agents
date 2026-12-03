---
inclusion: always
---

# Content Quality: Writing Rules, References, Definition of Done

## Writing rules

- Write for a senior engineer who is new to AI and Python. Skip general programming basics.
  Explain what is specific to Python and to AI.
- **Python is the only programming language named or shown anywhere** in the repository,
  including comments, commit messages, docs, and cheat sheets. Compare to concepts, not languages.
  (`scripts/check_language_mentions.py` enforces this in CI with a deny-list.)
- Every concept gets three layers, in order: plain-English analogy → real-world example →
  technical deep dive (mechanics, math explained in words, trade-offs, failure modes,
  when NOT to use it).
- Anchor every new concept to something the learner knows (interfaces, DI, schema validation,
  async, middleware, unit tests, REST, DB indexes, caching, queues).
- Plain, direct sentences. One idea per sentence. Active voice. No hype words
  ("revolutionary", "game-changing"). Describe things at their real size, with numbers.
- Math: show the formula, then explain every symbol and what the formula *does* in words,
  then show the same thing in NumPy.
- Diagrams in Mermaid. Every diagram has a one-sentence caption saying what to notice.
- Measured claims only. If a lesson says "chunking strategy X improves recall", `main.py` prints
  the measured numbers on the bundled dataset, and the README shows them.
- Lesson IDs (`06.01`), terms, and names stay consistent with `docs/glossary.md`.
  The first use of a glossary term in a lesson is bolded and the glossary links back to that lesson.
- Do not copy or closely paraphrase passages from external sources. Summarize in original words and link out.

## External reference rules ("Go Deeper")

- 2–5 resources per lesson. Each entry has: type label, difficulty, title + author, link,
  and one sentence on WHY it is worth reading.
  - Type labels: 📄 Article/Paper, 📘 Book, 🎥 Video, 🛠 Docs
  - Difficulty: Beginner / Intermediate / Advanced
  - Format: `- 📄 **Title** — Author (Intermediate). Why it is worth reading. [link](https://...)`
- Prefer stable, authoritative sources: official docs and specifications (Python, PyTorch,
  Hugging Face, MCP spec, A2A spec, provider docs), original papers (Attention Is All You Need,
  ReAct, RAG), well-known educators and books (3Blue1Brown, Karpathy's "Neural Networks: Zero to
  Hero", Jay Alammar, Sebastian Raschka's "Build a Large Language Model (From Scratch)",
  Chip Huyen's "AI Engineering", Anthropic's "Building Effective Agents").
- **Never invent URLs.** Only include a URL that was fetched and confirmed to resolve to the
  intended content. Otherwise list the resource by title and author only and append
  `(link unverified)`. `scripts/check_links.py` must report every broken link.

## Definition of Done (per lesson)

A lesson is complete only when ALL are true:

- [ ] README follows the template in `structure.md` completely (verified by `scripts/check_structure.py`)
- [ ] `main.py` was executed in the terminal and produced the documented output
      (the "Run It" sample is pasted from a real run, trimmed but not edited)
- [ ] `test_lesson.py` passes with `FakeLLM` (no network, no keys)
- [ ] `ruff check` and `ruff format --check` pass
- [ ] Exercises have reference solutions in `solutions/` that pass their tests
- [ ] Prerequisites link only to earlier lessons
- [ ] All links verified or marked `(link unverified)`
- [ ] No mention of any programming language other than Python
- [ ] Module README and root README tables updated

A lesson task in `tasks.md` is not marked complete until the above is true. If a criterion cannot
be met in the current environment (e.g. no GPU, no network), the task stays open and the gap is
written down in the task and in the final report.

## Git conventions

- Default branch `main`. Conventional Commits: `feat(module-06): add RAG from scratch lesson`,
  `docs: ...`, `ci: ...`, `fix(common): ...`, `chore: ...`.
- Commit after each completed module at minimum. Push after each module once lint, types, and
  tests pass locally. Never force-push to `main`.
