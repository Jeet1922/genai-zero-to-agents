import tomllib
from types import ModuleType

import pytest

from common.config import REPO_ROOT

PYPROJECT = {
    "project": {"dependencies": ["httpx>=0.28,<1", "Pydantic_Settings>=2.6"]},
    "dependency-groups": {
        "dev": ["pytest>=8", "ruff"],
        "python": ["httpx>=0.28", "numpy>=2.1"],
        "all": [{"include-group": "dev"}],
    },
}


def test_requirement_name(lesson):
    m = lesson("main.py")
    assert m.requirement_name("pydantic>=2.10,<3") == "pydantic"
    assert m.requirement_name("python_dotenv>=1") == "python-dotenv"


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    out = capsys.readouterr().out
    assert "[Step 5]" in out and "pydantic" in out


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("pydantic>=2.10,<3", ("pydantic", ">=2.10,<3")),
        ("Pydantic_Settings >= 2.6", ("pydantic-settings", ">=2.6")),
        ("rich", ("rich", "")),
        ("uvicorn[standard]>=0.32", ("uvicorn", ">=0.32")),
        ("zope.interface==7.0", ("zope-interface", "==7.0")),
    ],
)
def test_parse_requirement(exercises: ModuleType, spec, expected):
    assert exercises.parse_requirement(spec) == expected


def test_groups_for(exercises: ModuleType):
    assert exercises.groups_for("httpx", PYPROJECT) == ["project", "python"]
    assert exercises.groups_for("pydantic-settings", PYPROJECT) == ["project"]
    assert exercises.groups_for("torch", PYPROJECT) == []


def test_unlocked_requirements(exercises: ModuleType):
    lock = {"package": [{"name": "httpx"}, {"name": "pydantic-settings"}, {"name": "pytest"}]}
    assert exercises.unlocked_requirements(PYPROJECT, lock) == ["numpy", "ruff"]


def test_this_repo_is_fully_locked(exercises: ModuleType):
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert exercises.unlocked_requirements(pyproject, lock) == []
