# Contributing

Thanks for helping improve the course. Fixes to explanations, broken links, failing lessons,
and clearer exercises are all welcome.

## Ground rules

- **Audience.** Readers are experienced developers who are new to AI and Python. Do not explain
  general programming basics; do explain what is specific to Python and to AI.
- **Python only.** Do not name or compare to other programming languages anywhere (docs,
  comments, commit messages). Compare to software engineering concepts instead.
  `scripts/check_language_mentions.py` enforces this.
- **Lesson template.** Every lesson README follows the template in
  [`.kiro/steering/structure.md`](.kiro/steering/structure.md). `scripts/check_structure.py`
  enforces the headings and file layout.
- **Measured claims.** If a lesson says one approach beats another, `main.py` measures it.
- **References.** Only add links you have opened and confirmed. If you cannot confirm a link,
  list the resource by title and author and add `(link unverified)`.

## Workflow

1. Fork, then create a branch: `git checkout -b fix/06-chunking-typo`.
2. Install: `make setup MODULE=<NN>` for the module you are changing.
3. Make the change. Run the lesson: `make run-lesson LESSON=<module>/<lesson>`.
4. Check everything: `make lint test`.
5. Commit with [Conventional Commits](https://www.conventionalcommits.org/):
   `fix(module-06): correct chunk overlap explanation`, `docs: ...`, `feat(module-08): ...`.
6. Open a pull request against `main`. CI must pass.

## Changing dependencies

Edit `pyproject.toml` (put the package in the right dependency group), run `uv lock`, and commit
both files. On feature branches CI regenerates and commits `uv.lock` if you forget.
Record any version change in the "Library versions" line of the affected lesson READMEs.
