"""01.06 exercises: reading project metadata. Run the checks with:

uv run pytest modules/01-python-for-developers/06-packaging-and-environments --target=exercises
"""

from typing import Any


# Exercise 1 (easy)
def parse_requirement(spec: str) -> tuple[str, str]:
    """Split a requirement string into (normalized name, version specifier).

    parse_requirement("pydantic>=2.10,<3") == ("pydantic", ">=2.10,<3")
    parse_requirement("Pydantic_Settings >= 2.6") == ("pydantic-settings", ">=2.6")
    parse_requirement("rich") == ("rich", "")
    Normalize names: lowercase, "_" and "." become "-". Remove all spaces from the specifier.
    Ignore extras like "uvicorn[standard]>=0.32" -> ("uvicorn", ">=0.32").
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def groups_for(package: str, pyproject: dict[str, Any]) -> list[str]:
    """Which places declare `package`? Return a sorted list containing "project" if it is a
    core dependency, plus the name of every dependency group that lists it.
    `pyproject` is the dict from tomllib.loads(...). Compare normalized names.
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def unlocked_requirements(pyproject: dict[str, Any], lock: dict[str, Any]) -> list[str]:
    """Return normalized names of declared requirements (core and all groups) that are
    missing from the lockfile, sorted. A non-empty result means someone edited
    pyproject.toml without running `uv lock`.
    `lock` is tomllib.loads(uv.lock text); its packages are lock["package"], each with a "name".
    """
    raise NotImplementedError("TODO: exercise 3")
