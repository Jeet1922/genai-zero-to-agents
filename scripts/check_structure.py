"""Check that every lesson follows the course template.

Run it with:
    uv run python scripts/check_structure.py

For each lesson folder (modules/NN-module/NN-lesson/) it checks:
  * the five lesson files exist
  * README.md has the header lines and every template heading, in order
  * Prerequisites only link to earlier lessons
and that every module folder has a README.md. Exits 1 if anything is wrong.
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULES_DIR = REPO_ROOT / "modules"

REQUIRED_FILES = [
    "README.md",
    "main.py",
    "exercises.py",
    "solutions/exercises.py",
    "test_lesson.py",
]
REQUIRED_HEADINGS = [
    "Learning Objectives",
    "Connecting to What You Know",
    "The Big Idea (Plain English)",
    "Where You've Seen This",
    "How It Actually Works",
    "Code Walkthrough",
    "Run It",
    "Experiment",
    "Exercises",
    "Common Pitfalls",
    "Industry Reality Check",
    "Key Takeaways",
    "Go Deeper",
    "Next",
]
NUMBERED = re.compile(r"^(\d{2})-[a-z0-9]+(?:-[a-z0-9]+)*$")
TITLE = re.compile(r"^# (\d{2})\.(\d{2}) — .+")
LINK_TARGET = re.compile(r"\]\(([^)]+)\)")


def lesson_id(path: Path, modules_dir: Path = MODULES_DIR) -> tuple[int, int] | None:
    """(module, lesson) numbers for a lesson folder path, or None if it is not one."""
    parts = path.resolve().relative_to(modules_dir.resolve()).parts
    if len(parts) < 2:
        return None
    module, lesson = NUMBERED.match(parts[0]), NUMBERED.match(parts[1])
    if not module or not lesson:
        return None
    return int(module.group(1)), int(lesson.group(1))


def lesson_dirs(modules_dir: Path = MODULES_DIR) -> list[Path]:
    return sorted(
        lesson
        for module in modules_dir.iterdir()
        if module.is_dir() and NUMBERED.match(module.name)
        for lesson in module.iterdir()
        if lesson.is_dir() and NUMBERED.match(lesson.name)
    )


def check_readme(
    lesson: Path, current: tuple[int, int], modules_dir: Path = MODULES_DIR
) -> list[str]:
    readme = lesson / "README.md"
    if not readme.exists():
        return []
    text = readme.read_text(encoding="utf-8")
    lines = text.splitlines()
    errors: list[str] = []

    if not lines or not TITLE.match(lines[0]):
        errors.append("first line must be '# MM.LL — Title'")
    header = "\n".join(lines[1:4])
    for label in ("> Prerequisites:", "Time:", "Requires:", "> Library versions:"):
        if label not in header:
            errors.append(f"header is missing '{label}'")

    headings = [line[3:].strip() for line in lines if line.startswith("## ")]
    position = -1
    for required in REQUIRED_HEADINGS:
        if required not in headings:
            errors.append(f"missing heading '## {required}'")
            continue
        index = headings.index(required)
        if index < position:
            errors.append(f"heading '## {required}' is out of order")
        position = max(position, index)

    prereq_line = next((line for line in lines[:4] if line.startswith("> Prerequisites:")), "")
    for target in LINK_TARGET.findall(prereq_line):
        if target.startswith("http"):
            continue
        resolved = (lesson / target.split("#")[0]).resolve()
        try:
            linked = lesson_id(resolved, modules_dir)
        except ValueError:
            linked = None
        if linked is None:
            continue
        if linked >= current:
            errors.append(f"prerequisite {target} is not an earlier lesson")
    return errors


def check_all(modules_dir: Path = MODULES_DIR) -> list[str]:
    problems: list[str] = []
    if not modules_dir.exists():
        return problems
    for module in sorted(p for p in modules_dir.iterdir() if p.is_dir()):
        if not NUMBERED.match(module.name):
            problems.append(f"{module.name}: module folders must look like 'NN-kebab-case'")
        elif not (module / "README.md").exists():
            problems.append(f"{module.name}: missing module README.md")
    for lesson in lesson_dirs(modules_dir):
        name = lesson.relative_to(modules_dir).as_posix()
        current = lesson_id(lesson, modules_dir)
        assert current is not None
        for required in REQUIRED_FILES:
            if not (lesson / required).exists():
                problems.append(f"{name}: missing {required}")
        problems += [f"{name}: {e}" for e in check_readme(lesson, current, modules_dir)]
    return problems


def main() -> int:
    problems = check_all()
    for problem in problems:
        print(problem)
    count = len(lesson_dirs()) if MODULES_DIR.exists() else 0
    print(f"\nChecked {count} lessons: {len(problems)} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
