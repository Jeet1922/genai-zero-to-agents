"""01.01: Python's mental model.

Demonstrates, on support-ticket data: names are labels bound to objects; mutation vs.
rebinding; identity (`is`) vs. equality (`==`); dynamic but strong typing; truthiness;
"everything is an object" (functions and classes included); and EAFP error handling.

Run it with:
    uv run python modules/01-python-for-developers/01-pythons-mental-model/main.py
    # or
    make run-lesson LESSON=01-python-for-developers/01-pythons-mental-model
"""

import copy

from common import run_main
from common.utils import banner, show, step


def tag_ticket(ticket: dict[str, object], tag: str, tags: list[str] = []) -> list[str]:  # noqa: B006
    """BUGGY ON PURPOSE: the default list is created once, when `def` runs, and then shared."""
    tags.append(tag)
    ticket["tags"] = tags
    return tags


def tag_ticket_fixed(
    ticket: dict[str, object], tag: str, tags: list[str] | None = None
) -> list[str]:
    """The idiom: use None as the default and create a fresh list inside the call."""
    tags = [] if tags is None else tags
    tags.append(tag)
    ticket["tags"] = tags
    return tags


def first_response_hours(ticket: dict[str, object]) -> float | None:
    """EAFP: try the operation, handle the specific failures you expect."""
    try:
        return int(ticket["first_response_minutes"]) / 60  # type: ignore[call-overload]
    except KeyError:
        return None  # field missing
    except (TypeError, ValueError):
        return None  # field present but not a number


def main() -> None:
    banner("01.01 Python's mental model")

    step(1, "Names are labels on objects, not boxes that hold values")
    ticket = {"id": "T-10001", "category": "returns", "tags": ["refund"]}
    alias = ticket  # a second label on the SAME dict, no copy is made
    alias["category"] = "billing"
    show("category after alias edit", ticket["category"])
    show("alias is ticket", alias is ticket)
    show("id(ticket) == id(alias)", id(ticket) == id(alias))

    step(2, "Shallow vs. deep copies")
    shallow = copy.copy(ticket)
    deep = copy.deepcopy(ticket)
    ticket["tags"].append("vip")  # type: ignore[attr-defined]
    show("original tags", ticket["tags"])
    show("shallow copy tags", shallow["tags"])
    show("deep copy tags", deep["tags"])

    step(3, "Equality (==) compares values; identity (is) compares objects")
    a = ["shipping", "billing"]
    b = ["shipping", "billing"]
    show("a == b", a == b)
    show("a is b", a is b)
    show("idiom for None checks", "if owner is None: ...")

    step(4, "Mutation vs. rebinding")
    priorities = ["low", "medium"]
    same = priorities
    priorities.append("high")  # mutates the object both names point to
    show("after append, same", same)
    priorities = [*priorities, "urgent"]  # builds a NEW list and rebinds only this name
    show("after rebinding, same", same)
    show("after rebinding, priorities", priorities)

    step(5, "The mutable default argument trap")
    t1, t2 = {"id": "T-1"}, {"id": "T-2"}
    tag_ticket(t1, "refund")
    tag_ticket(t2, "damaged")
    show("buggy: T-2 tags", t2["tags"])
    t3, t4 = {"id": "T-3"}, {"id": "T-4"}
    tag_ticket_fixed(t3, "refund")
    tag_ticket_fixed(t4, "damaged")
    show("fixed: T-4 tags", t4["tags"])
    show("buggy default now holds", tag_ticket.__defaults__)

    step(6, "Dynamic typing, but strong typing")
    value: object = "42"
    show("type('42')", type(value).__name__)
    value = 42  # the same name can be rebound to an object of another type
    show("type(42)", type(value).__name__)
    try:
        print("42" + 1)  # type: ignore[operator]
    except TypeError as err:
        show("'42' + 1 raises TypeError", err)
    show("int('42') + 1", int("42") + 1)

    step(7, "Truthiness: empty containers, 0, '', and None are falsy")
    for candidate in ([], ["refund"], "", "late", 0, 3, None, {}):
        show(repr(candidate), "truthy" if candidate else "falsy")

    step(8, "Everything is an object, including functions and classes")
    show("type(first_response_hours)", type(first_response_hours).__name__)
    show("its __name__ attribute", first_response_hours.__name__)
    show("type(dict)", type(dict).__name__)
    handlers = {"hours": first_response_hours, "upper": str.upper}  # functions stored as values
    show("handlers['upper']('urgent')", handlers["upper"]("urgent"))
    show("dir(str), first 6 public", [n for n in dir(str) if not n.startswith("_")][:6])

    step(9, "EAFP: ask forgiveness, not permission")
    for record in (
        {"first_response_minutes": "90"},
        {"first_response_minutes": "n/a"},
        {},
    ):
        show(
            f"minutes={record.get('first_response_minutes', '<missing>')!r}",
            first_response_hours(record),
        )


if __name__ == "__main__":
    run_main(main)
