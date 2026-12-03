"""01.09 exercises: a small API and a resilient client. Run the checks with:

uv run pytest modules/01-python-for-developers/09-http-clients-and-fastapi --target=exercises
"""

import httpx2
from fastapi import FastAPI


# Exercises 1 and 2 build one app.
def create_app() -> FastAPI:
    """Return a NEW FastAPI app each call (no shared state between apps) with:

    Exercise 1 (easy):
      GET /health  -> 200 {"status": "ok"}
      GET /version -> 200 {"version": "0.1.0"}

    Exercise 2 (medium):
      POST /refunds with JSON {"order_id": "HP-123456", "amount": 19.99, "reason": "duplicate"}
        - order_id must match ^HP-\\d{6}$, amount must be > 0 and <= 1000, reason >= 3 chars
        - on success: 201 with {"refund_id": "R-0001", "order_id": ..., "amount": ..., "status": "pending"}
          refund ids count up per app: R-0001, R-0002, ...
        - invalid input: FastAPI's automatic 422
      GET /refunds/{refund_id} -> 200 with the same JSON, or 404 {"detail": "R-9999 not found"}
    Hint: define a Pydantic model for the request body; keep a dict and itertools.count
    inside create_app so each app has its own state.
    """
    raise NotImplementedError("TODO: exercises 1 and 2")


# Exercise 3 (hard)
class TrackingNotFoundError(Exception):
    """The carrier does not know this tracking id (HTTP 404)."""


def fetch_tracking(client: httpx2.Client, tracking_id: str, attempts: int = 3) -> str:
    """GET /track/{tracking_id} and return the JSON "status" field.

    - HTTP 404: raise TrackingNotFoundError immediately (retrying will not help)
    - HTTP 5xx or httpx2.TransportError (includes timeouts): retry, up to `attempts` calls total
    - after the last attempt: raise httpx2.HTTPStatusError for a 5xx (response.raise_for_status()),
      or re-raise the last TransportError
    - any other 4xx: raise httpx2.HTTPStatusError immediately
    """
    raise NotImplementedError("TODO: exercise 3")
