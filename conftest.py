"""Shared pytest configuration for the whole course.

Lesson folders start with digits and contain hyphens (`06-rag/01-rag-from-scratch`), so they
are not importable packages. Tests load sibling files by path with the `lesson` fixture:

    def test_main_runs(lesson):
        main = lesson("main.py")
        main.main()

    def test_exercise_one(exercises):     # solutions/exercises.py, or exercises.py with
        assert exercises.word_count("a b") == 2   # `pytest --target=exercises`
"""

import hashlib
import importlib.util
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest

from common.config import get_settings
from common.llm import FakeEmbedder, FakeLLM

OPT_IN_MARKERS = {
    "integration": "--run-integration",
    "docker": "--run-docker",
    "gpu": "--run-gpu",
}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--target",
        choices=["solutions", "exercises"],
        default="solutions",
        help="Check the reference solutions (default) or your own exercises.py.",
    )
    for marker, flag in OPT_IN_MARKERS.items():
        parser.addoption(flag, action="store_true", help=f"Run tests marked '{marker}'.")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        for marker, flag in OPT_IN_MARKERS.items():
            if marker in item.keywords and not config.getoption(flag):
                item.add_marker(pytest.mark.skip(reason=f"needs {flag}"))


def load_module(path: Path) -> ModuleType:
    """Import a Python file by path under a unique module name."""
    digest = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:10]
    name = f"lesson_{digest}_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _offline_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test runs against the fake provider unless it explicitly opts in to a real one."""
    monkeypatch.setenv("GENAI_PROVIDER", "fake")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def lesson(request: pytest.FixtureRequest) -> Callable[[str], ModuleType]:
    """Load a file that sits next to the requesting test file, e.g. lesson("main.py")."""
    folder = Path(str(request.path)).parent

    def _load(filename: str) -> ModuleType:
        return load_module(folder / filename)

    return _load


@pytest.fixture
def exercises(request: pytest.FixtureRequest) -> ModuleType:
    """The lesson's exercises: reference solutions by default, yours with --target=exercises."""
    folder = Path(str(request.path)).parent
    if request.config.getoption("--target") == "exercises":
        return load_module(folder / "exercises.py")
    return load_module(folder / "solutions" / "exercises.py")


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
