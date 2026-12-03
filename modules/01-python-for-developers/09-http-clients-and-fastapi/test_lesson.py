from types import ModuleType

import httpx2
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api(lesson):
    m = lesson("main.py")
    fresh = m.TicketRepository()  # isolated state for this test
    m.app.dependency_overrides[m.get_repository] = lambda: fresh
    yield m, TestClient(m.app)
    m.app.dependency_overrides.clear()


def test_ticket_crud(api):
    _, client = api
    created = client.post("/tickets", json={"subject": "Where is my order?", "body": "Late."})
    assert created.status_code == 201
    body = created.json()
    assert body["priority"] == "medium" and body["status"] == "open"
    assert client.get(f"/tickets/{body['ticket_id']}").status_code == 200
    assert client.get("/tickets/T-1").status_code == 404
    assert client.post("/tickets", json={"subject": "x"}).status_code == 422
    assert client.get("/tickets", params={"limit": 0}).status_code == 422


def test_retry_helper(lesson):
    m = lesson("main.py")
    m.carrier_api.flaky_calls = 0
    with httpx2.Client(
        base_url="https://c.example", transport=httpx2.MockTransport(m.carrier_api)
    ) as c:
        assert m.get_with_retry(c, "/track/1ZFLAKY").status_code == 200
        assert m.get_with_retry(c, "/track/NOPE").status_code == 404


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 8]" in capsys.readouterr().out


def test_health_and_version(exercises: ModuleType):
    client = TestClient(exercises.create_app())
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/version").json() == {"version": "0.1.0"}


def test_refunds(exercises: ModuleType):
    client = TestClient(exercises.create_app())
    payload = {"order_id": "HP-207604", "amount": 19.99, "reason": "duplicate"}
    first = client.post("/refunds", json=payload)
    assert first.status_code == 201
    assert first.json() == {
        "refund_id": "R-0001",
        "order_id": "HP-207604",
        "amount": 19.99,
        "status": "pending",
    }
    assert client.post("/refunds", json=payload).json()["refund_id"] == "R-0002"
    assert client.get("/refunds/R-0001").json()["amount"] == 19.99
    missing = client.get("/refunds/R-9999")
    assert missing.status_code == 404 and missing.json() == {"detail": "R-9999 not found"}
    for bad in (
        {**payload, "order_id": "207604"},
        {**payload, "amount": 0},
        {**payload, "amount": 5000},
        {**payload, "reason": "x"},
    ):
        assert client.post("/refunds", json=bad).status_code == 422
    # a second app has its own counter
    assert (
        TestClient(exercises.create_app()).post("/refunds", json=payload).json()["refund_id"]
        == "R-0001"
    )


def scripted(*outcomes):
    """A MockTransport that returns (or raises) the given outcomes in order, recording calls."""
    calls = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.url.path)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return httpx2.Response(outcome, json={"status": "delivered"})

    return httpx2.Client(
        base_url="https://carrier.example", transport=httpx2.MockTransport(handler)
    ), calls


def test_fetch_tracking_success_after_retries(exercises: ModuleType):
    client, calls = scripted(503, httpx2.ConnectError("reset"), 200)
    assert exercises.fetch_tracking(client, "1Z9") == "delivered"
    assert calls == ["/track/1Z9"] * 3


def test_fetch_tracking_not_found_is_immediate(exercises: ModuleType):
    client, calls = scripted(404, 200)
    with pytest.raises(exercises.TrackingNotFoundError):
        exercises.fetch_tracking(client, "BAD")
    assert len(calls) == 1


def test_fetch_tracking_gives_up(exercises: ModuleType):
    client, calls = scripted(503, 503, 503)
    with pytest.raises(httpx2.HTTPStatusError):
        exercises.fetch_tracking(client, "1Z9")
    assert len(calls) == 3
    client, _ = scripted(httpx2.ReadTimeout("slow"), httpx2.ReadTimeout("slow"))
    with pytest.raises(httpx2.ReadTimeout):
        exercises.fetch_tracking(client, "1Z9", attempts=2)
    client, calls = scripted(400)
    with pytest.raises(httpx2.HTTPStatusError):
        exercises.fetch_tracking(client, "1Z9")
    assert len(calls) == 1
