"""Reference solutions for 01.08."""

import math
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from typing import Protocol

TARGET_MINUTES = {"urgent": 30, "high": 120, "medium": 480, "low": 1440}


class Ticket(Protocol):
    ticket_id: str
    priority: str
    created_at: datetime
    responded_at: datetime | None


def minutes_left(ticket: Ticket, now: datetime) -> float:
    if ticket.priority not in TARGET_MINUTES:
        raise ValueError(f"unknown priority: {ticket.priority}")
    deadline = ticket.created_at + timedelta(minutes=TARGET_MINUTES[ticket.priority])
    measured_at = ticket.responded_at or now
    return (deadline - measured_at).total_seconds() / 60


def breached(tickets: Iterable[Ticket], now: datetime) -> list[str]:
    late = [(minutes_left(t, now), t.ticket_id) for t in tickets]
    return [ticket_id for left, ticket_id in sorted(late) if left < 0]


class Pager(Protocol):
    def page(self, ticket_id: str, minutes_overdue: int) -> None: ...


class BreachMonitor:
    def __init__(self, pager: Pager, clock: Callable[[], datetime]) -> None:
        self.pager = pager
        self.clock = clock
        self.paged: set[str] = set()

    def poll(self, tickets: Iterable[Ticket]) -> list[str]:
        now = self.clock()
        sent: list[str] = []
        for ticket in tickets:
            left = minutes_left(ticket, now)
            if left >= 0 or ticket.ticket_id in self.paged:
                continue
            try:
                self.pager.page(ticket.ticket_id, math.floor(-left))
            except Exception:  # one failing page must not stop the rest
                continue
            self.paged.add(ticket.ticket_id)
            sent.append(ticket.ticket_id)
        return sent
