from types import ModuleType

import pytest


def test_module_table_is_complete(lesson):
    main = lesson("main.py")
    modules = main.read_module_table()
    assert [m.number for m in modules] == [f"{n:02d}" for n in range(16)]
    assert all(m.hours > 0 for m in modules)
    assert all("](" not in m.title for m in modules)


def test_main_prints_each_step(lesson, capsys):
    lesson("main.py").main()
    out = capsys.readouterr().out
    for marker in ("[Step 1]", "[Step 2]", "[Step 3]", "weeks to finish"):
        assert marker in out


def test_parse_lesson_id(exercises: ModuleType):
    assert exercises.parse_lesson_id("06.01") == (6, 1)
    assert exercises.parse_lesson_id("15.10") == (15, 10)
    for bad in ("6.1", "06-01", "06.1a", "06.01.02", ""):
        with pytest.raises(ValueError):
            exercises.parse_lesson_id(bad)


def test_next_lesson(exercises: ModuleType):
    ids = ["01.02", "00.01", "10.01", "01.01", "09.04"]
    assert exercises.next_lesson(ids, set()) == "00.01"
    assert exercises.next_lesson(ids, {"00.01"}) == "01.01"
    assert exercises.next_lesson(ids, {"00.01", "01.01", "01.02"}) == "09.04"
    assert exercises.next_lesson(ids, set(ids)) is None


def test_finish_weeks(exercises: ModuleType):
    assert exercises.finish_weeks({"00": 1, "01": 10, "02": 8}, 6) == {"00": 1, "01": 2, "02": 4}
    assert exercises.finish_weeks({"00": 6, "01": 6}, 6) == {"00": 1, "01": 2}
    with pytest.raises(ValueError):
        exercises.finish_weeks({"00": 1}, 0)
