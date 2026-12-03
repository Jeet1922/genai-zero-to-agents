import pytest

from common.errors import SetupError, exit_missing, require, run_main
from common.utils import banner, show, step, table


def test_require_names_the_group() -> None:
    with pytest.raises(SetupError) as info:
        require("a_package_that_does_not_exist", "vector")
    assert "uv sync --inexact --group vector" in info.value.fix


def test_run_main_turns_setup_error_into_friendly_exit(capsys: pytest.CaptureFixture[str]) -> None:
    def broken() -> None:
        raise SetupError("Ollama is not reachable.", "Run 'ollama serve'.")

    with pytest.raises(SystemExit) as info:
        run_main(broken)
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "Setup problem: Ollama is not reachable." in err
    assert "Traceback" not in err


def test_output_helpers(capsys: pytest.CaptureFixture[str]) -> None:
    banner("Lesson")
    step(1, "Load data")
    show("rows", 3)
    table(["name", "score"], [["alpha", 0.91], ["beta", 0.5]])
    out = capsys.readouterr().out
    assert "[Step 1] Load data" in out
    assert "rows" in out and "3" in out
    assert "alpha  0.91" in out


def test_exit_missing(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        try:
            import a_package_that_does_not_exist  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            exit_missing(exc, "python")
    assert info.value.code == 2
    assert "uv sync --inexact --group python" in capsys.readouterr().err
