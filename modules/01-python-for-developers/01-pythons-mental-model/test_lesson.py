from types import ModuleType

import pytest


def test_buggy_default_is_shared_and_fixed_is_not(lesson):
    main = lesson("main.py")
    a, b = {}, {}
    main.tag_ticket_fixed(a, "x")
    main.tag_ticket_fixed(b, "y")
    assert b["tags"] == ["y"]
    first = main.tag_ticket({}, "p")
    second = main.tag_ticket({}, "q")
    assert first is second  # the shared default list


def test_first_response_hours(lesson):
    main = lesson("main.py")
    assert main.first_response_hours({"first_response_minutes": "90"}) == 1.5
    assert main.first_response_hours({"first_response_minutes": None}) is None
    assert main.first_response_hours({}) is None


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    out = capsys.readouterr().out
    assert "[Step 9]" in out
    assert "'42' + 1 raises TypeError" in out


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([], "list (falsy)"),
        ("late", "str (truthy)"),
        (None, "NoneType (falsy)"),
        (0.0, "float (falsy)"),
    ],
)
def test_describe(exercises: ModuleType, value, expected):
    assert exercises.describe(value) == expected


def test_add_note(exercises: ModuleType):
    assert exercises.add_note("a") == ["a"]
    assert exercises.add_note("b") == ["b"]
    mine = ["existing"]
    result = exercises.add_note("  new  ", mine)
    assert result is mine and mine == ["existing", "new"]
    assert exercises.add_note("   ") == []


def test_merge_tickets(exercises: ModuleType):
    base = {"id": "T-1", "tags": ["refund"], "customer": {"tier": "plus", "flags": ["vip"]}}
    update = {"tags": ["refund", "damaged"], "customer": {"tier": "pro"}, "priority": "high"}
    merged = exercises.merge_tickets(base, update)
    assert merged == {
        "id": "T-1",
        "tags": ["refund", "damaged"],
        "customer": {"tier": "pro", "flags": ["vip"]},
        "priority": "high",
    }
    merged["customer"]["flags"].append("x")
    merged["tags"].append("y")
    assert base == {"id": "T-1", "tags": ["refund"], "customer": {"tier": "plus", "flags": ["vip"]}}
    assert update["tags"] == ["refund", "damaged"]
