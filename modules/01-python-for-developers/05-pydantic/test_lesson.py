from decimal import Decimal
from types import ModuleType

import pytest
from pydantic import ValidationError


def test_good_payload_is_coerced(lesson):
    m = lesson("main.py")
    event = m.TicketEvent.model_validate_json(m.PAYLOADS[0])
    assert event.refund_amount == Decimal("19.99")
    assert event.customer.email == "ada@example.com"


def test_bad_payload_reports_every_field(lesson):
    m = lesson("main.py")
    with pytest.raises(ValidationError) as info:
        m.TicketEvent.model_validate_json(m.PAYLOADS[1])
    fields = {e["loc"][0] for e in info.value.errors()}
    assert {"ticket_id", "created_at", "category", "subject", "customer", "priority"} <= fields


def test_cross_field_rule(lesson):
    m = lesson("main.py")
    with pytest.raises(ValidationError, match="refund_amount requires order_id"):
        m.TicketEvent.model_validate_json(m.PAYLOADS[2])


def test_triage_schema_lists_required_fields(lesson):
    m = lesson("main.py")
    schema = m.TriageDecision.model_json_schema()
    assert set(schema["required"]) == {"category", "priority", "summary", "needs_human"}
    assert schema["properties"]["priority"]["enum"] == ["low", "medium", "high", "urgent"]


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 7]" in capsys.readouterr().out


def test_shipping_address(exercises: ModuleType):
    addr = exercises.ShippingAddress(name="  Ada Lovelace ", postal_code="97201-1234", country="us")
    assert (addr.name, addr.postal_code, addr.country) == ("Ada Lovelace", "97201-1234", "US")
    assert exercises.ShippingAddress(name="Lee", postal_code="10001").country == "US"
    for bad in (
        {"name": "", "postal_code": "97201"},
        {"name": "A", "postal_code": "9720"},
        {"name": "A", "postal_code": "97201", "country": "USA"},
    ):
        with pytest.raises(ValidationError):
            exercises.ShippingAddress(**bad)


def test_refund_request(exercises: ModuleType):
    ok = exercises.RefundRequest(order_total="120.00", refund="19.99", reason="duplicate charge")
    assert ok.refund == Decimal("19.99")
    with pytest.raises(ValidationError, match="refund exceeds order total"):
        exercises.RefundRequest(order_total="10", refund="11", reason="too much")
    with pytest.raises(ValidationError):
        exercises.RefundRequest(order_total="0", refund="0", reason="zero order")


def test_parse_jsonl(exercises: ModuleType):
    text = "\n".join(
        [
            '{"order_total": "50", "refund": "10", "reason": "late delivery"}',
            "",
            '{"order_total": "50", "refund": "-1", "reason": "bad"}',
            "{not json",
        ]
    )
    valid, errors = exercises.parse_jsonl(text, exercises.RefundRequest)
    assert len(valid) == 1
    assert any(e.startswith("line 3: refund:") for e in errors)
    assert any(e.startswith("line 3: reason:") for e in errors)
    assert any(e.startswith("line 4: <json>:") for e in errors)
