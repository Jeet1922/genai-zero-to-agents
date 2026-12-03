from datetime import datetime
from decimal import Decimal
from types import ModuleType

import pytest


def test_ticket_sorting_and_validation(lesson):
    m = lesson("main.py")
    a = m.Ticket(m.Priority.LOW, datetime(2026, 10, 2), "T-1", "x")
    b = m.Ticket(m.Priority.URGENT, datetime(2026, 10, 1), "T-2", "y")
    c = m.Ticket(m.Priority.URGENT, datetime(2026, 10, 3), "T-3", "z")
    assert [t.ticket_id for t in sorted([a, b, c], reverse=True)] == ["T-3", "T-2", "T-1"]
    assert a.tags is not m.Ticket(m.Priority.LOW, datetime(2026, 10, 2), "T-4", "w").tags
    with pytest.raises(ValueError):
        m.Ticket(m.Priority.LOW, datetime(2026, 10, 2), "bad", "x")


def test_protocol_escalation(lesson):
    m = lesson("main.py")
    email, pager = m.EmailNotifier(), m.PagerNotifier(on_call="someone-else")
    ticket = m.Ticket(m.Priority.HIGH, datetime(2026, 10, 1), "T-9", "Seam leaking")
    assert m.escalate(ticket, [email, pager]) == 1
    assert email.outbox[0][1] == "[HIGH] T-9: Seam leaking"
    assert isinstance(email, m.Notifier)


def test_mypy_finds_both_errors(lesson):
    m = lesson("main.py")
    report = m.run_mypy(m.MYPY_SNIPPET)
    assert 'Argument 1 to "escalate" has incompatible type "SmsNotifier"' in report
    assert "Incompatible types in assignment" in report


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 6]" in capsys.readouterr().out


def test_money(exercises: ModuleType):
    money = exercises.Money
    total = money(Decimal("10.5"), "USD") + money(Decimal("0.25"), "USD")
    assert total == money(Decimal("10.75"), "USD")
    assert str(money(Decimal("59.9"), "EUR")) == "59.90 EUR"
    with pytest.raises(ValueError):
        money(Decimal("1"), "usd")
    with pytest.raises(ValueError):
        money(Decimal("1"), "USD") + money(Decimal("1"), "EUR")
    with pytest.raises(AttributeError):  # FrozenInstanceError subclasses AttributeError
        total.amount = Decimal("0")


RULES = {
    "billing": ["charged", "invoice", "refund"],
    "shipping": ["tracking", "delivered", "transit"],
    "returns": ["return", "exchange", "refund"],
}


def test_keyword_classifier(exercises: ModuleType):
    clf = exercises.KeywordClassifier(RULES)
    assert clf.classify("I was CHARGED twice, please refund") == "billing"
    assert clf.classify("Tracking says delivered but nothing arrived") == "shipping"
    assert clf.classify("I want to return it. Return label please, refund to card") == "returns"
    assert clf.classify("refund") == "billing"  # tie -> first listed
    assert clf.classify("How does the jacket fit?") == "other"


def test_accuracy_accepts_any_classifier(exercises: ModuleType):
    class AlwaysShipping:
        def classify(self, text: str) -> str:
            return "shipping"

    labeled = [("where is it", "shipping"), ("charged twice", "billing")]
    assert exercises.accuracy(AlwaysShipping(), labeled) == 0.5
    assert (
        exercises.accuracy(exercises.KeywordClassifier(RULES), [("charged twice", "billing")])
        == 1.0
    )
    assert exercises.accuracy(AlwaysShipping(), []) == 0.0
