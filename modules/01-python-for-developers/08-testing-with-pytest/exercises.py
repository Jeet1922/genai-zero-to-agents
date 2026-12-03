"""01.08 exercises: code written to be testable. Run the checks with:

    uv run pytest modules/01-python-for-developers/08-testing-with-pytest --target=exercises

Then read test_lesson.py: it shows how each function is tested with fixtures,
parametrize, and Mock. Bonus: add one more test of your own for each exercise.
"""

from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Protocol

TARGET_MINUTES = {"urgent": 30, "high": 120, "medium": 480, "low": 1440}


class Ticket(Protocol):
    ticket_id: str
    priority: str
    created_at: datetime
    responded_at: datetime | None


# Exercise 1 (easy)
def minutes_left(ticket: Ticket, now: datetime) -> float:
    """Minutes until the ticket's first-response deadline (negative once breached).
    If the ticket already has a response (responded_at is set), measure at responded_at
    instead of now. Raise ValueError for an unknown priority.
    """
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def breached(tickets: Iterable[Ticket], now: datetime) -> list[str]:
    """IDs of tickets whose deadline has passed, most overdue first."""
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
class Pager(Protocol):
    def page(self, ticket_id: str, minutes_overdue: int) -> None: ...


class BreachMonitor:
    """Call `poll(tickets)` periodically. Page once per breached ticket, never twice for the
    same ticket, and return the list of ticket IDs paged during this poll.
    `minutes_overdue` is the positive whole number of minutes past the deadline (rounded down).
    The clock is injected so tests can control time; if the pager raises an exception for one
    ticket, keep going with the others and retry that ticket on the next poll.
    """

    def __init__(self, pager: Pager, clock: Callable[[], datetime]) -> None:
        raise NotImplementedError("TODO: exercise 3")

    def poll(self, tickets: Iterable[Ticket]) -> list[str]:
        raise NotImplementedError("TODO: exercise 3")
