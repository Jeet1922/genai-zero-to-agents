import itertools
from types import ModuleType

import pytest

ROWS = [
    {"category": "shipping", "priority": "high", "first_response_minutes": "30"},
    {"category": "returns", "priority": "low", "first_response_minutes": "300"},
    {"category": "shipping", "priority": "high", "first_response_minutes": "90"},
    {"category": "billing", "priority": "low", "first_response_minutes": "100"},
    {"category": "returns", "priority": "medium", "first_response_minutes": "200"},
    {"category": "account", "priority": "low", "first_response_minutes": "500"},
]


def test_read_tickets_is_lazy_and_complete(lesson):
    main = lesson("main.py")
    gen = main.read_tickets()
    assert iter(gen) is gen  # generators are their own iterators
    rows = list(gen)
    assert len(rows) == 500
    assert rows[0]["ticket_id"] == "T-10001"


def test_countdown_and_filter(lesson):
    main = lesson("main.py")
    assert list(main.Countdown(3)) == [3, 2, 1]
    urgent = list(main.only(main.read_tickets(), priority="urgent"))
    assert urgent and all(t["priority"] == "urgent" for t in urgent)


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    out = capsys.readouterr().out
    assert "[Step 7]" in out and "less memory when streaming" in out


def test_top_categories(exercises: ModuleType):
    assert exercises.top_categories(ROWS, 2) == [("returns", 2), ("shipping", 2)]
    assert exercises.top_categories(ROWS, 10)[-1] == ("billing", 1)
    assert exercises.top_categories([], 3) == []


def test_median_minutes_by(exercises: ModuleType):
    assert exercises.median_minutes_by(ROWS, "priority") == {
        "high": 60.0,
        "low": 300.0,
        "medium": 200.0,
    }
    assert list(exercises.median_minutes_by(ROWS, "category")) == [
        "account",
        "billing",
        "returns",
        "shipping",
    ]


def test_sliding_windows(exercises: ModuleType):
    assert list(exercises.sliding_windows("abcde", 3)) == [
        ("a", "b", "c"),
        ("b", "c", "d"),
        ("c", "d", "e"),
    ]
    assert list(exercises.sliding_windows("abcde", 2, step=2)) == [("a", "b"), ("c", "d")]
    assert list(exercises.sliding_windows("ab", 3)) == []
    infinite = (str(i) for i in itertools.count())
    assert next(exercises.sliding_windows(infinite, 2, step=5)) == ("0", "1")
    with pytest.raises(ValueError):
        list(exercises.sliding_windows("abc", 0))
