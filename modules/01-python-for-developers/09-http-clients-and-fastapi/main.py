"""01.09: HTTP clients with httpx2, and a small API service with FastAPI.

Builds a ticket service (Pydantic request/response models, path and query parameters,
dependency injection, 201/404/422 responses) and calls it in-process with TestClient. Then uses
httpx2 against a simulated carrier API to show timeouts, status handling, a retry loop, and
concurrent async requests. Module 14 grows this into a streaming LLM service.

Run it with:
    uv run python modules/01-python-for-developers/09-http-clients-and-fastapi/main.py
    # serve it for real (open http://127.0.0.1:8000/docs):
    uv run python modules/01-python-for-developers/09-http-clients-and-fastapi/main.py --serve
"""

import asyncio
import itertools
import sys
import time
from datetime import UTC, datetime
from typing import Annotated, Literal

import httpx2
from pydantic import BaseModel, Field

from common import exit_missing, require, run_main
from common.utils import banner, show, step

try:
    from fastapi import Depends, FastAPI, HTTPException, Query, status
    from fastapi.testclient import TestClient
except ImportError as exc:
    exit_missing(exc, "python")

Priority = Literal["low", "medium", "high", "urgent"]


# --- API models: the request/response contract ----------------------------------------
class TicketIn(BaseModel):
    subject: str = Field(min_length=3, max_length=120)
    body: str = Field(min_length=1)
    priority: Priority = "medium"


class Ticket(TicketIn):
    ticket_id: str
    status: Literal["open", "closed"] = "open"
    created_at: datetime


# --- A repository injected with Depends --------------------------------------------------
class TicketRepository:
    """In-memory storage. A real service would use a database behind the same methods."""

    def __init__(self) -> None:
        self._tickets: dict[str, Ticket] = {}
        self._ids = itertools.count(10001)

    def add(self, data: TicketIn) -> Ticket:
        ticket = Ticket(
            ticket_id=f"T-{next(self._ids)}", created_at=datetime.now(UTC), **data.model_dump()
        )
        self._tickets[ticket.ticket_id] = ticket
        return ticket

    def get(self, ticket_id: str) -> Ticket | None:
        return self._tickets.get(ticket_id)

    def search(self, priority: Priority | None, limit: int) -> list[Ticket]:
        found = [t for t in self._tickets.values() if priority is None or t.priority == priority]
        return found[:limit]


_repository = TicketRepository()


def get_repository() -> TicketRepository:
    """Dependency provider. Tests replace it with app.dependency_overrides."""
    return _repository


Repo = Annotated[TicketRepository, Depends(get_repository)]

app = FastAPI(title="Harbor & Pine ticket service", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/tickets", status_code=status.HTTP_201_CREATED)
def create_ticket(data: TicketIn, repo: Repo) -> Ticket:
    return repo.add(data)  # FastAPI validated `data` before this line runs


@app.get("/tickets/{ticket_id}")
def read_ticket(ticket_id: str, repo: Repo) -> Ticket:
    ticket = repo.get(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"{ticket_id} not found")
    return ticket


@app.get("/tickets")
def list_tickets(
    repo: Repo,
    priority: Priority | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[Ticket]:
    return repo.search(priority, limit)


# --- A simulated upstream API for the httpx2 demos -----------------------------------------
def carrier_api(request: httpx2.Request) -> httpx2.Response:
    """httpx2.MockTransport handler: answers like a carrier tracking API would."""
    tracking_id = request.url.path.rsplit("/", 1)[-1]
    if tracking_id == "1ZFLAKY":
        carrier_api.flaky_calls += 1  # type: ignore[attr-defined]
        if carrier_api.flaky_calls < 3:  # type: ignore[attr-defined]
            return httpx2.Response(503, json={"error": "try again"})
    if tracking_id.startswith("1Z"):
        return httpx2.Response(200, json={"tracking_id": tracking_id, "status": "in_transit"})
    return httpx2.Response(404, json={"error": "unknown tracking id"})


carrier_api.flaky_calls = 0  # type: ignore[attr-defined]


def get_with_retry(client: httpx2.Client, url: str, attempts: int = 3) -> httpx2.Response:
    """Retry on 5xx responses and transport errors; return anything else immediately."""
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(url)
        except httpx2.TransportError:
            if attempt == attempts:
                raise
            continue
        if response.status_code < 500 or attempt == attempts:
            return response
        print(f"    attempt {attempt}: HTTP {response.status_code}, retrying")
    raise AssertionError("unreachable")


def main() -> None:
    banner("01.09 httpx2 and FastAPI")

    step(1, "Call the FastAPI app in-process with TestClient")
    client = TestClient(app)
    created = client.post(
        "/tickets",
        json={
            "subject": "Seam leaking",
            "body": "My tent leaked in light rain.",
            "priority": "high",
        },
    )
    show("POST /tickets", f"{created.status_code} {created.json()['ticket_id']}")
    ticket_id = created.json()["ticket_id"]
    show(f"GET /tickets/{ticket_id}", client.get(f"/tickets/{ticket_id}").json()["subject"])
    show("GET /tickets/T-99999", f"{(r := client.get('/tickets/T-99999')).status_code} {r.json()}")
    show(
        "GET /tickets?priority=high",
        [t["ticket_id"] for t in client.get("/tickets", params={"priority": "high"}).json()],
    )

    step(2, "Validation errors become 422 responses automatically")
    bad = client.post("/tickets", json={"subject": "Hi", "priority": "critical"})
    show("status", bad.status_code)
    for err in bad.json()["detail"]:
        print(f"    - {'.'.join(map(str, err['loc']))}: {err['msg']}")
    show("GET /tickets?limit=500", client.get("/tickets", params={"limit": 500}).status_code)

    step(3, "Dependency override: swap the repository (how tests isolate state)")
    app.dependency_overrides[get_repository] = TicketRepository  # a fresh, empty repo per request
    show("GET /tickets with override", client.get("/tickets").json())
    app.dependency_overrides.clear()

    step(4, "OpenAPI schema generated from the type hints")
    spec = client.get("/openapi.json").json()
    show("paths", sorted(spec["paths"]))
    show("TicketIn required fields", spec["components"]["schemas"]["TicketIn"]["required"])

    step(5, "httpx2 client: base URL, timeouts, status handling")
    transport = httpx2.MockTransport(carrier_api)
    with httpx2.Client(
        base_url="https://carrier.example", transport=transport, timeout=2.0
    ) as http:
        r = http.get("/track/1Z999AA1")
        show("200 response JSON", r.json())
        r = http.get("/track/ABC")
        show("404 is not an exception", f"{r.status_code} {r.json()}")
        try:
            r.raise_for_status()
        except httpx2.HTTPStatusError as err:
            show("raise_for_status()", type(err).__name__)

        step(6, "Retry on 503")
        r = get_with_retry(http, "/track/1ZFLAKY")
        show("final status after retries", r.status_code)

    step(7, "Timeouts")

    def slow_transport(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("read timed out", request=request)  # what a slow server causes

    with httpx2.Client(transport=httpx2.MockTransport(slow_transport), timeout=0.1) as http:
        try:
            http.get("https://carrier.example/track/1ZSLOW")
        except httpx2.TimeoutException as err:
            show("timeout raises", type(err).__name__)

    step(8, "Concurrent requests with AsyncClient")

    async def track_many(ids: list[str]) -> list[str]:
        async def handler(request: httpx2.Request) -> httpx2.Response:
            await asyncio.sleep(0.1)  # 100 ms per call
            return carrier_api(request)

        async with httpx2.AsyncClient(
            base_url="https://carrier.example", transport=httpx2.MockTransport(handler)
        ) as http:
            responses = await asyncio.gather(*(http.get(f"/track/{i}") for i in ids))
        return [r.json()["status"] for r in responses]

    start = time.perf_counter()
    statuses = asyncio.run(track_many([f"1Z{n:04d}" for n in range(10)]))
    show(
        "10 lookups",
        f"{statuses.count('in_transit')} in transit in {time.perf_counter() - start:.2f} s",
    )


if __name__ == "__main__":
    if "--serve" in sys.argv:
        uvicorn = require("uvicorn", "python")
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        run_main(main)
