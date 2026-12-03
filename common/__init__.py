"""Shared code for every lesson: settings, friendly errors, output helpers, LLM providers."""

from common.errors import SetupError, exit_missing, require, run_main

__all__ = ["SetupError", "exit_missing", "require", "run_main"]
