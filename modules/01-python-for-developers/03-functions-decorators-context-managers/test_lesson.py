import os
from types import ModuleType

import pytest


def test_retry_backs_off_exponentially_and_gives_up(lesson):
    main = lesson("main.py")
    delays: list[float] = []
    calls = {"n": 0}

    @main.retry(attempts=4, base_delay=0.5, sleep=delays.append)
    def always_fails() -> None:
        calls["n"] += 1
        raise TimeoutError("slow upstream")

    with pytest.raises(TimeoutError):
        always_fails()
    assert calls["n"] == 4
    assert delays == [0.5, 1.0, 2.0]


def test_retry_does_not_retry_other_errors(lesson):
    main = lesson("main.py")

    @main.retry(attempts=3, sleep=lambda s: None)
    def bad_input() -> None:
        raise ValueError("not retryable")

    with pytest.raises(ValueError):
        bad_input()


def test_temporary_env_restores(lesson, monkeypatch):
    main = lesson("main.py")
    monkeypatch.delenv("COURSE_TEST_VAR", raising=False)
    with main.temporary_env(COURSE_TEST_VAR="1"):
        assert os.environ["COURSE_TEST_VAR"] == "1"
    assert "COURSE_TEST_VAR" not in os.environ


def test_parameters(lesson):
    main = lesson("main.py")
    assert main.shipping_quote(2.0, "domestic") == 9.5
    with pytest.raises(TypeError):
        main.shipping_quote(weight_kg=2.0, zone="domestic")  # positional-only
    assert main.log_event("refund", "T-1", by="a") == "refund T-1 by=a"


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    out = capsys.readouterr().out
    assert "[retry]" in out and "[timed]" in out and "[budget] used 4/3" in out


def test_make_id_generator(exercises: ModuleType):
    first = exercises.make_id_generator("T-")
    second = exercises.make_id_generator("INV-", start=41)
    assert [first(), first()] == ["T-0001", "T-0002"]
    assert second() == "INV-0041"
    assert first() == "T-0003"


def test_memoize(exercises: ModuleType):
    calls: list[int] = []

    @exercises.memoize
    def slow_square(x: int) -> int:
        """Square a number slowly."""
        calls.append(x)
        return x * x

    assert [slow_square(3), slow_square(3), slow_square(4)] == [9, 9, 16]
    assert calls == [3, 4]
    assert (slow_square.hits, slow_square.misses) == (1, 2)
    assert slow_square.__name__ == "slow_square"
    with pytest.raises(TypeError):
        slow_square(x=3)


def test_collect_errors(exercises: ModuleType):
    with exercises.collect_errors(ValueError, KeyError) as errors:
        int("not a number")
    assert len(errors) == 1 and isinstance(errors[0], ValueError)

    with exercises.collect_errors(ValueError) as errors:
        pass
    assert errors == []

    with pytest.raises(ZeroDivisionError), exercises.collect_errors(ValueError):
        1 / 0  # noqa: B018

    with pytest.raises(ValueError), exercises.collect_errors():
        int("x")
