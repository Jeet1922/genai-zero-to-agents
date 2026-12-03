"""Friendly setup errors.

A learner who has not started Ollama, not installed a dependency group, or not set an API key
should see one clear sentence about the problem and one about the fix, not a stack trace.
"""

import importlib
import sys
from collections.abc import Callable
from types import ModuleType
from typing import NoReturn


class SetupError(Exception):
    """Something about the learner's environment is missing. Carries a human-readable fix."""

    def __init__(self, problem: str, fix: str) -> None:
        super().__init__(f"{problem} Fix: {fix}")
        self.problem = problem
        self.fix = fix


def require(module_name: str, group: str) -> ModuleType:
    """Import an optional dependency, or raise a SetupError naming the uv group that provides it."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise SetupError(
            problem=f"The package '{module_name}' is not installed.",
            fix=f"Install this module's dependencies with: uv sync --inexact --group {group}",
        ) from exc


def exit_missing(exc: ImportError, group: str) -> NoReturn:
    """For module-level imports of optional packages: print the fix and exit, no stack trace.

    try:
        import numpy as np
    except ImportError as exc:
        exit_missing(exc, "python")
    """
    print(f"\nSetup problem: the package '{exc.name}' is not installed.", file=sys.stderr)
    print(f"How to fix it: uv sync --inexact --group {group}", file=sys.stderr)
    sys.exit(2)


def run_main(main: Callable[[], None]) -> None:
    """Run a lesson's main() and turn SetupError into a short message and exit code 2."""
    try:
        main()
    except SetupError as err:
        print(f"\nSetup problem: {err.problem}", file=sys.stderr)
        print(f"How to fix it: {err.fix}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
