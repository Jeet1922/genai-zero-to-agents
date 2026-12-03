from dataclasses import dataclass
from datetime import datetime, timedelta
from types import ModuleType
from unittest.mock import Mock, call

import pytest

T0 = datetime(2026, 10, 5, 9, 0)


@dataclass
class FakeTicket:
    ticket_id: str
    priority: str
    created_at: datetime = T0
    responded_at: datetime | None = None


def test_demo_suite_has_exactly_one_failure(lesson):
    m = lesson("main.py")
    import tempfile
    import textwrap
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "sla.py").write_text(textwrap.dedent(m.SLA_MODULE))
        (folder / "test_sla.py").write_text(textwrap.dedent(m.TEST_MODULE))
        code, output = m.run_pytest(folder)
    assert code == 1
    assert "12 passed" in output and "1 failed" in output
    assert "Differing items" in output


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 3]" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("priority", "elapsed", "expected"),
    [("urgent", 10, 20.0), ("urgent", 45, -15.0), ("low", 60, 1380.0)],
)
def test_minutes_left(exercises: ModuleType, priority, elapsed, expected):
    ticket = FakeTicket("T-1", priority)
    assert exercises.minutes_left(ticket, T0 + timedelta(minutes=elapsed)) == expected


def test_minutes_left_uses_response_time(exercises: ModuleType):
    answered = FakeTicket("T-1", "urgent", responded_at=T0 + timedelta(minutes=5))
    assert exercises.minutes_left(answered, T0 + timedelta(days=3)) == 25.0
    with pytest.raises(ValueError):
        exercises.minutes_left(FakeTicket("T-1", "critical"), T0)


def test_breached_sorted_most_overdue_first(exercises: ModuleType):
    tickets = [
        FakeTicket("T-a", "high"),  # 120 min target
        FakeTicket("T-b", "urgent"),  # 30 min target
        FakeTicket("T-c", "low"),
    ]
    assert exercises.breached(tickets, T0 + timedelta(minutes=150)) == ["T-b", "T-a"]


@pytest.fixture
def clock():
    """A controllable clock: tests move time forward by assigning clock.now."""

    class Clock:
        now = T0

        def __call__(self) -> datetime:
            return self.now

    return Clock()


def test_monitor_pages_once(exercises: ModuleType, clock):
    pager = Mock()
    monitor = exercises.BreachMonitor(pager, clock)
    tickets = [FakeTicket("T-1", "urgent"), FakeTicket("T-2", "low")]
    assert monitor.poll(tickets) == []
    clock.now = T0 + timedelta(minutes=45, seconds=30)
    assert monitor.poll(tickets) == ["T-1"]
    assert monitor.poll(tickets) == []
    pager.page.assert_called_once_with("T-1", 15)


def test_monitor_retries_after_pager_failure(exercises: ModuleType, clock):
    pager = Mock()
    pager.page.side_effect = [ConnectionError("pager down"), None, None]
    monitor = exercises.BreachMonitor(pager, clock)
    tickets = [FakeTicket("T-1", "urgent"), FakeTicket("T-2", "urgent")]
    clock.now = T0 + timedelta(minutes=40)
    assert monitor.poll(tickets) == ["T-2"]
    assert monitor.poll(tickets) == ["T-1"]
    assert pager.page.call_args_list == [call("T-1", 10), call("T-2", 10), call("T-1", 10)]
