"""01.08: Testing with pytest: fixtures, parametrization, monkeypatch, and mocks.

Writes a small SLA (service-level agreement) module and its test file into a temporary folder,
runs pytest on them in a subprocess, and prints the report. One test fails on purpose so you can
see pytest's assertion introspection. The same techniques test every later lesson, including
replacing an LLM with a fake.

Run it with:
    uv run python modules/01-python-for-developers/08-testing-with-pytest/main.py
    # or
    make run-lesson LESSON=01-python-for-developers/08-testing-with-pytest
"""

import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from common import run_main
from common.utils import banner, show, step

SLA_MODULE = '''
"""Support SLA rules: how fast each priority must get a first response."""
import os
from datetime import datetime, timedelta
from typing import Callable, Protocol

TARGET_MINUTES = {"urgent": 30, "high": 120, "medium": 480, "low": 1440}


def response_deadline(created_at: datetime, priority: str) -> datetime:
    if priority not in TARGET_MINUTES:
        raise ValueError(f"unknown priority: {priority}")
    return created_at + timedelta(minutes=TARGET_MINUTES[priority])


def is_breached(created_at: datetime, priority: str, now: datetime) -> bool:
    return now > response_deadline(created_at, priority)


def escalation_channel() -> str:
    """Configured by environment variable, with a default."""
    return os.environ.get("SLA_ESCALATION_CHANNEL", "#support-leads")


class Notifier(Protocol):
    def send(self, channel: str, message: str) -> None: ...


class Escalator:
    """Notifies a channel about breached tickets. Clock and notifier are injected."""

    def __init__(self, notifier: Notifier, clock: Callable[[], datetime] = datetime.now) -> None:
        self.notifier = notifier
        self.clock = clock

    def check(self, ticket_id: str, created_at: datetime, priority: str) -> bool:
        if not is_breached(created_at, priority, self.clock()):
            return False
        self.notifier.send(escalation_channel(), f"{ticket_id} breached its {priority} SLA")
        return True
'''

TEST_MODULE = '''
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest

import sla

CREATED = datetime(2026, 10, 5, 9, 0)


@pytest.fixture
def notifier():
    """A test double that records calls. spec= makes it reject methods Notifier lacks."""
    return Mock(spec=sla.Notifier)


@pytest.fixture
def frozen_clock():
    """Fixtures can yield: code after `yield` is teardown."""
    now = {"value": CREATED}
    yield lambda: now["value"]
    now.clear()


@pytest.mark.parametrize(
    ("priority", "minutes"),
    [("urgent", 30), ("high", 120), ("medium", 480), ("low", 1440)],
)
def test_deadline_per_priority(priority, minutes):
    assert sla.response_deadline(CREATED, priority) == CREATED + timedelta(minutes=minutes)


def test_unknown_priority_is_rejected():
    with pytest.raises(ValueError, match="unknown priority"):
        sla.response_deadline(CREATED, "critical")


@pytest.mark.parametrize(
    ("elapsed", "breached"),
    [(29, False), (30, False), (31, True)],
    ids=["before", "exactly-at-deadline", "after"],
)
def test_breach_boundary(elapsed, breached):
    assert sla.is_breached(CREATED, "urgent", CREATED + timedelta(minutes=elapsed)) is breached


def test_escalator_notifies_once_breached(notifier):
    late = lambda: CREATED + timedelta(hours=3)  # noqa: E731
    escalator = sla.Escalator(notifier, clock=late)
    assert escalator.check("T-10042", CREATED, "high") is True
    notifier.send.assert_called_once_with("#support-leads", "T-10042 breached its high SLA")


def test_escalator_stays_quiet_in_time(notifier, frozen_clock):
    assert sla.Escalator(notifier, clock=frozen_clock).check("T-1", CREATED, "low") is False
    notifier.send.assert_not_called()


def test_channel_from_environment(monkeypatch):
    monkeypatch.setenv("SLA_ESCALATION_CHANNEL", "#pager")  # undone after the test
    assert sla.escalation_channel() == "#pager"


def test_report_written_to_tmp_path(tmp_path):
    report = tmp_path / "breaches.csv"
    report.write_text("ticket_id,priority\\nT-10042,high\\n")
    assert report.read_text().splitlines()[1] == "T-10042,high"


def test_deliberately_failing_to_show_the_report():
    expected = {"T-10042": "high", "T-10043": "urgent"}
    actual = {"T-10042": "high", "T-10043": "medium"}
    assert actual == expected
'''


def run_pytest(folder: Path) -> tuple[int, str]:
    """Run pytest in a subprocess so it uses only the files in `folder`."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(folder),
            "-v",
            "-p",
            "no:cacheprovider",
            "--no-header",
        ],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc.returncode, proc.stdout.replace(str(folder), "<tmp>")


def main() -> None:
    banner("01.08 Testing with pytest")

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        step(1, "Write a module under test and its tests")
        (folder / "sla.py").write_text(textwrap.dedent(SLA_MODULE), encoding="utf-8")
        (folder / "test_sla.py").write_text(textwrap.dedent(TEST_MODULE), encoding="utf-8")
        show("files", sorted(p.name for p in folder.iterdir()))
        show("tests defined", TEST_MODULE.count("\ndef test_"))

        step(2, "Run pytest (one failure is intentional)")
        code, output = run_pytest(folder)
        for line in output.rstrip().splitlines():
            print("  " + line)

        step(3, "Read the result")
        show("pytest exit code", f"{code} (0 = all passed, 1 = some failed)")
        passed = output.count(" PASSED")
        failed = output.count(" FAILED")
        show("passed / failed", f"{passed} / {failed}")
        print("  The parametrized tests count once per parameter set, so 8 functions run 13 cases.")


if __name__ == "__main__":
    run_main(main)
