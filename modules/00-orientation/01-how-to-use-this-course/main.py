"""00.01: How to use this course.

Reads the course's own module table from the root README, shows which modules and lessons
exist on disk, and turns your weekly study hours into a rough finish date.

Run it with:
    uv run python modules/00-orientation/01-how-to-use-this-course/main.py
    # or
    make run-lesson LESSON=00-orientation/01-how-to-use-this-course
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from common import run_main
from common.utils import banner, show, step, table

REPO_ROOT = Path(__file__).resolve().parents[3]
README = REPO_ROOT / "README.md"
MODULES_DIR = REPO_ROOT / "modules"
HOURS_PER_WEEK = 6  # change this to your own budget

# A module table row looks like: | 06 | Retrieval-Augmented Generation | ... | 10 h | ... |
ROW = re.compile(r"^\|\s*(\d{2})\s*\|\s*([^|]+?)\s*\|[^|]*\|\s*([\d.]+)\s*h\s*\|")
# Titles of published modules are Markdown links: [Title](path). Keep only the text.
LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")


@dataclass(frozen=True)
class Module:
    number: str
    title: str
    hours: float


def read_module_table(readme: Path = README) -> list[Module]:
    """Parse the module table in the root README (the single source of truth for time estimates)."""
    modules = []
    for line in readme.read_text(encoding="utf-8").splitlines():
        if match := ROW.match(line):
            number, title, hours = match.groups()
            modules.append(Module(number, LINK.sub(r"\1", title), float(hours)))
    return modules


def lessons_on_disk(modules_dir: Path = MODULES_DIR) -> dict[str, list[str]]:
    """Map module number -> lesson folder names that exist right now."""
    found: dict[str, list[str]] = {}
    for module_dir in sorted(modules_dir.glob("[0-9][0-9]-*")):
        lessons = sorted(p.name for p in module_dir.glob("[0-9][0-9]-*") if p.is_dir())
        found[module_dir.name[:2]] = lessons
    return found


def main() -> None:
    banner("00.01 How to use this course")

    step(1, "Read the module table from README.md")
    modules = read_module_table()
    show("modules in the course", len(modules))
    total = sum(m.hours for m in modules)
    show("total estimated time", f"{total:.0f} hours")

    step(2, "Check which modules and lessons are on disk")
    on_disk = lessons_on_disk()
    rows = []
    for m in modules:
        lessons = on_disk.get(m.number, [])
        rows.append([m.number, m.title, f"{m.hours:g} h", len(lessons)])
    table(["#", "module", "time", "lessons on disk"], rows)

    step(3, f"Turn {HOURS_PER_WEEK} study hours per week into a plan")
    weeks = math.ceil(total / HOURS_PER_WEEK)
    show("weeks to finish", weeks)
    show("months", f"{weeks / 4.33:.1f}")
    lesson_dirs = sorted(MODULES_DIR.glob("[0-9][0-9]-*/[0-9][0-9]-*/"))
    start = lesson_dirs[0].relative_to(REPO_ROOT).as_posix() if lesson_dirs else "no lessons yet"
    show("start here", start)

    print("\nNext: 00.02 sets up Python 3.12, uv, and Ollama on your machine.")


if __name__ == "__main__":
    run_main(main)
