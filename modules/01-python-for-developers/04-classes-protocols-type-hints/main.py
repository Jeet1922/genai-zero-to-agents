"""01.04: Classes, dataclasses, Enums, Protocols, type hints, and mypy.

Models support tickets three ways (plain class, dataclass, frozen dataclass), orders them by an
Enum priority, defines a structural `Notifier` Protocol with two unrelated implementations,
and runs mypy on a snippet to show a type error caught before the code ever runs.
The Protocol pattern here is exactly how `common/llm` makes LLM providers interchangeable.

Run it with:
    uv run python modules/01-python-for-developers/04-classes-protocols-type-hints/main.py
    # or
    make run-lesson LESSON=01-python-for-developers/04-classes-protocols-type-hints
"""

import tempfile
import textwrap
from dataclasses import FrozenInstanceError, asdict, dataclass, field
from datetime import datetime
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

from common import SetupError, require, run_main
from common.utils import banner, show, step


# --- 1. A plain class ----------------------------------------------------------------------
class PlainTicket:
    """Everything written by hand: __init__, __repr__, __eq__, and a computed property."""

    def __init__(self, ticket_id: str, subject: str, minutes_open: int) -> None:
        self.ticket_id = ticket_id
        self.subject = subject
        self.minutes_open = minutes_open

    @property
    def hours_open(self) -> float:  # read like an attribute: ticket.hours_open
        return self.minutes_open / 60

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "PlainTicket":  # alternative constructor
        return cls(row["ticket_id"], row["subject"], int(row["minutes_open"]))

    def __repr__(self) -> str:
        return f"PlainTicket({self.ticket_id!r}, {self.subject!r}, {self.minutes_open})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PlainTicket):
            return NotImplemented
        return (self.ticket_id, self.subject, self.minutes_open) == (
            other.ticket_id,
            other.subject,
            other.minutes_open,
        )


# --- 2. Enums ------------------------------------------------------------------------------
class Priority(IntEnum):
    """IntEnum members compare as integers, so sorting by priority just works."""

    LOW = 1
    MEDIUM = 2
    HIGH = 3
    URGENT = 4


class Channel(StrEnum):
    """StrEnum members are strings, so they serialize to JSON and CSV cleanly."""

    EMAIL = "email"
    CHAT = "chat"
    PHONE = "phone"


# --- 3. Dataclasses ------------------------------------------------------------------------
@dataclass(order=True)
class Ticket:
    """The same fields, with __init__/__repr__/__eq__ generated. order=True adds <, >, sorting."""

    # Sort key fields first: dataclass ordering compares fields in declaration order.
    priority: Priority
    created_at: datetime
    ticket_id: str = field(compare=False)
    subject: str = field(compare=False)
    channel: Channel = field(default=Channel.EMAIL, compare=False)
    tags: list[str] = field(default_factory=list, compare=False)  # never a shared [] default

    def __post_init__(self) -> None:
        if not self.ticket_id.startswith("T-"):
            raise ValueError(f"ticket_id must start with 'T-', got {self.ticket_id!r}")


@dataclass(frozen=True, slots=True)
class SLA:
    """Immutable value object: hashable, safe to share, usable as a dict key."""

    priority: Priority
    first_response_minutes: int


# --- 4. Protocols: structural interfaces ---------------------------------------------------
@runtime_checkable
class Notifier(Protocol):
    """Anything with a `send(recipient, message) -> bool` method satisfies this, no inheritance."""

    def send(self, recipient: str, message: str) -> bool: ...


class EmailNotifier:
    def __init__(self) -> None:
        self.outbox: list[tuple[str, str]] = []

    def send(self, recipient: str, message: str) -> bool:
        self.outbox.append((recipient, message))
        return True


class PagerNotifier:
    """Unrelated class, same shape. It never mentions Notifier."""

    def __init__(self, on_call: str) -> None:
        self.on_call = on_call
        self.pages = 0

    def send(self, recipient: str, message: str) -> bool:
        self.pages += 1
        return recipient == self.on_call


def escalate(ticket: Ticket, notifiers: list[Notifier]) -> int:
    """Depends only on the Protocol. Returns how many notifiers accepted the message."""
    message = f"[{ticket.priority.name}] {ticket.ticket_id}: {ticket.subject}"
    return sum(n.send("oncall@harborpine.example", message) for n in notifiers)


MYPY_SNIPPET = """
from typing import Protocol

class Notifier(Protocol):
    def send(self, recipient: str, message: str) -> bool: ...

class SmsNotifier:
    def send(self, phone: str) -> bool:   # wrong signature
        return True

def escalate(notifier: Notifier) -> None:
    notifier.send("oncall", "T-10042 is urgent")

escalate(SmsNotifier())
minutes: int = "ninety"
"""


def run_mypy(source: str) -> str:
    """Type-check a snippet with mypy's Python API and return its report."""
    mypy_api = require("mypy.api", "dev")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "snippet.py"
        path.write_text(textwrap.dedent(source), encoding="utf-8")
        config = Path(tmp) / "mypy.ini"  # isolate from the repo's own [tool.mypy] settings
        config.write_text("[mypy]\n", encoding="utf-8")
        args = [str(path), "--config-file", str(config), "--no-error-summary", "--no-incremental"]
        stdout, stderr, _status = mypy_api.run(args)
    return (str(stdout) + str(stderr)).replace(str(path), "snippet.py")


def main() -> None:
    banner("01.04 Classes, dataclasses, Protocols, type hints, mypy")

    step(1, "A plain class with a property and a classmethod")
    plain = PlainTicket.from_row(
        {"ticket_id": "T-10007", "subject": "Seam leaking", "minutes_open": "135"}
    )
    show("repr", plain)
    show("hours_open (property)", plain.hours_open)
    show("== a copy", plain == PlainTicket("T-10007", "Seam leaking", 135))

    step(2, "Dataclasses generate the boilerplate; order=True enables sorting")
    tickets = [
        Ticket(
            Priority.LOW, datetime(2026, 10, 2, 9), "T-10031", "Sizing advice for Summit 45L Pack"
        ),
        Ticket(
            Priority.URGENT,
            datetime(2026, 10, 2, 11),
            "T-10035",
            "Safety issue with Ember Camp Stove",
        ),
        Ticket(Priority.HIGH, datetime(2026, 10, 1, 16), "T-10022", "Seam leaking", Channel.CHAT),
        Ticket(
            Priority.URGENT,
            datetime(2026, 10, 1, 8),
            "T-10002",
            "Charged twice for order HP-207604",
        ),
    ]
    for t in sorted(tickets, reverse=True):  # highest priority first, then newest
        show(t.ticket_id, f"{t.priority.name:<7} {t.created_at:%m-%d %H:%M}  {t.subject}")
    show("asdict(T-10022)", asdict(tickets[2]))
    try:
        Ticket(Priority.LOW, datetime(2026, 10, 1), "10001", "bad id")
    except ValueError as err:
        show("__post_init__ validation", err)

    step(3, "Frozen dataclasses are immutable and hashable")
    sla = SLA(Priority.URGENT, 30)
    try:
        sla.first_response_minutes = 60  # type: ignore[misc]
    except FrozenInstanceError as err:
        show("assignment to frozen field", type(err).__name__)
    targets = {SLA(Priority.URGENT, 30): "page on-call", SLA(Priority.LOW, 480): "queue"}
    show("SLA as dict key", targets[SLA(Priority.URGENT, 30)])

    step(4, "Enums")
    show("Priority.HIGH > Priority.MEDIUM", Priority.HIGH > Priority.MEDIUM)
    show("Priority['URGENT'].value", Priority["URGENT"].value)
    show("Channel('chat') is Channel.CHAT", Channel("chat") is Channel.CHAT)
    show("f'{Channel.PHONE}'", f"{Channel.PHONE}")

    step(5, "Protocols: structural typing (the pattern behind common/llm)")
    email, pager = EmailNotifier(), PagerNotifier(on_call="oncall@harborpine.example")
    accepted = escalate(tickets[1], [email, pager])
    show("notifiers that accepted", accepted)
    show("email outbox", email.outbox)
    show("isinstance(pager, Notifier)", isinstance(pager, Notifier))
    show("isinstance('text', Notifier)", isinstance("text", Notifier))

    step(6, "mypy catches type errors before the code runs")
    try:
        report = run_mypy(MYPY_SNIPPET)
    except SetupError:
        report = "mypy is not installed (uv sync installs it with the dev tools)"
    for line in report.strip().splitlines():
        print("  " + line)


if __name__ == "__main__":
    run_main(main)
