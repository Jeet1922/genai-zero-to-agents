import json
from types import ModuleType

import pytest
from pydantic import BaseModel, Field

from common.llm import FakeLLM, Message

GOOD = {
    "category": "billing",
    "priority": "high",
    "order_id": "HP-207604",
    "safety_risk": False,
    "summary": "Duplicate charge.",
}


def test_triage_with_one_retry(lesson, capsys):
    m = lesson("main.py")
    bad = json.dumps({**GOOD, "priority": "critical"})
    llm = FakeLLM([bad] + [json.dumps(GOOD)] * 10)
    m.main(provider=llm)
    out = capsys.readouterr().out
    assert "tickets needing a retry      1" in out
    assert "gave up after 3 calls        0" in out


def test_schema_rejects_bad_order_id(lesson):
    m = lesson("main.py")
    with pytest.raises(ValueError):
        m.TicketTriage.model_validate({**GOOD, "order_id": "207604"})


class Refund(BaseModel):
    order_id: str = Field(pattern=r"^HP-\d{6}$")
    amount: float = Field(gt=0)


def test_find_json_object(exercises: ModuleType):
    assert (
        exercises.find_json_object('Sure! {"a": {"b": "}"}} hope that helps') == '{"a": {"b": "}"}}'
    )
    assert exercises.find_json_object('x {"q": "say \\"hi\\" {"} y') == '{"q": "say \\"hi\\" {"}'
    assert exercises.find_json_object("no json here") is None


def test_validate_reply(exercises: ModuleType):
    ok, err = exercises.validate_reply(
        '```json\n{"order_id": "HP-123456", "amount": 19.99}\n```', Refund
    )
    assert ok == Refund(order_id="HP-123456", amount=19.99) and err == ""
    bad, err = exercises.validate_reply('{"order_id": "123", "amount": -1}', Refund)
    assert bad is None and "order_id" in err and "amount" in err
    assert exercises.validate_reply("nothing", Refund)[0] is None


def test_structured_call_retries_with_feedback(exercises: ModuleType):
    llm = FakeLLM(['{"order_id": "HP-1", "amount": 5}', '{"order_id": "HP-123456", "amount": 5}'])
    result, calls = exercises.structured_call(llm, [Message.user("refund HP-123456 $5")], Refund)
    assert calls == 2 and result.amount == 5
    second_request = llm.calls[1]["messages"]
    assert "order_id" in second_request[-1].content and llm.calls[1]["json_mode"] is True
    with pytest.raises(ValueError):
        exercises.structured_call(FakeLLM(["nope"] * 5), [Message.user("x")], Refund, max_retries=1)
