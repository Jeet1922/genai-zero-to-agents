"""01.06: Modules, packages, pyproject.toml, uv, and virtual environments.

Inspects this very repository: how `import common` is resolved, what `__name__` and
`sys.modules` are, what pyproject.toml declares (dependencies and groups), what uv.lock pins,
and which interpreter and environment are running the code.

Run it with:
    uv run python modules/01-python-for-developers/06-packaging-and-environments/main.py
    # or
    make run-lesson LESSON=01-python-for-developers/06-packaging-and-environments
"""

import importlib.metadata
import os
import re
import sys
import sysconfig
import tomllib
from pathlib import Path

import common
from common import run_main
from common.config import REPO_ROOT
from common.utils import banner, show, step, table

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


def requirement_name(spec: str) -> str:
    """'pydantic>=2.10,<3' -> 'pydantic' (normalized to lowercase with hyphens)."""
    match = NAME.match(spec.strip())
    return match.group(0).lower().replace("_", "-") if match else spec


def rel(path: str | Path) -> str:
    """Show paths inside the repo relative to it; leave other paths as they are."""
    absolute = Path(os.path.abspath(path))  # abspath keeps symlinks such as .venv/bin/python
    inside = absolute.is_relative_to(REPO_ROOT)
    return absolute.relative_to(REPO_ROOT).as_posix() if inside else str(path)


def main() -> None:
    banner("01.06 Packaging, modules, and environments")

    step(1, "Which interpreter and environment is running this?")
    show("sys.executable", rel(sys.executable))
    show("sys.prefix (the venv)", Path(sys.prefix).name)
    show("in a virtual environment?", sys.prefix != sys.base_prefix)
    show("site-packages", Path(sysconfig.get_paths()["purelib"]).name)

    step(2, "How `import common` was resolved")
    show("common.__file__", rel(common.__file__ or ""))
    show("this file's __name__", __name__)
    show("'common.llm' imported yet?", "common.llm" in sys.modules)
    show("first sys.path entry", rel(sys.path[0]))
    show("modules already loaded", len(sys.modules))

    step(3, "pyproject.toml: what the project declares")
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    show("name / version", f"{project['project']['name']} {project['project']['version']}")
    show("requires-python", project["project"]["requires-python"])
    show("core dependencies", [requirement_name(d) for d in project["project"]["dependencies"]])
    groups = {
        name: [d for d in deps if isinstance(d, str)]  # skip {include-group = ...} entries
        for name, deps in project.get("dependency-groups", {}).items()
    }
    table(
        ["group", "packages"],
        [[g, ", ".join(requirement_name(d) for d in deps)] for g, deps in groups.items()],
    )

    step(4, "uv.lock: what is actually pinned")
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    pinned = {p["name"]: p.get("version", "") for p in lock["package"]}
    show("packages in the lockfile", len(pinned))
    declared = [requirement_name(d) for d in project["project"]["dependencies"]]
    table(
        ["core package", "locked", "installed"],
        [[name, pinned.get(name, "-"), importlib.metadata.version(name)] for name in declared],
    )
    direct = set(declared) | {requirement_name(d) for deps in groups.values() for d in deps}
    transitive = sorted(set(pinned) - direct - {project["project"]["name"]})
    show("transitive (examples)", transitive[:6])

    step(5, "The `if __name__ == '__main__':` guard")
    print("  Run directly, this file's __name__ is '__main__', so main() runs.")
    print("  Imported by a test, __name__ is the module name, so main() does not run on import.")


if __name__ == "__main__":
    run_main(main)
