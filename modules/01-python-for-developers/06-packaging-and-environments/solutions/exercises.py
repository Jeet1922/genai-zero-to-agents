"""Reference solutions for 01.06."""

import re
from typing import Any

_REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*)$")


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirement(spec: str) -> tuple[str, str]:
    match = _REQUIREMENT.match(spec)
    if not match:
        raise ValueError(f"not a requirement: {spec!r}")
    name, specifier = match.groups()
    return _normalize(name), specifier.replace(" ", "")


def groups_for(package: str, pyproject: dict[str, Any]) -> list[str]:
    wanted = _normalize(package)
    places = []
    core = pyproject.get("project", {}).get("dependencies", [])
    if any(parse_requirement(d)[0] == wanted for d in core):
        places.append("project")
    for group, deps in pyproject.get("dependency-groups", {}).items():
        if any(isinstance(d, str) and parse_requirement(d)[0] == wanted for d in deps):
            places.append(group)
    return sorted(places)


def unlocked_requirements(pyproject: dict[str, Any], lock: dict[str, Any]) -> list[str]:
    declared = list(pyproject.get("project", {}).get("dependencies", []))
    for deps in pyproject.get("dependency-groups", {}).values():
        declared += [d for d in deps if isinstance(d, str)]  # skip {include-group = ...} tables
    locked = {_normalize(p["name"]) for p in lock.get("package", [])}
    return sorted({parse_requirement(d)[0] for d in declared} - locked)
