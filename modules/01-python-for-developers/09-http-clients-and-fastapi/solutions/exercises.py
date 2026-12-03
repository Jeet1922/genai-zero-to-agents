"""Reference solutions for 01.09."""

import itertools
from typing import Literal

import httpx2
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field


class RefundIn(BaseModel):
    order_id: str = Field(pattern=r"^HP-\d{6}$")
    amount: float = Field(gt=0, le=1000)
    reason: str = Field(min_length=3)


class Refund(BaseModel):
    refund_id: str
    order_id: str
    amount: float
    status: Literal["pending", "approved", "rejected"] = "pending"


def create_app() -> FastAPI:
    app = FastAPI()
    refunds: dict[str, Refund] = {}
    ids = itertools.count(1)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/version")
    def version() -> dict[str, str]:
        return {"version": "0.1.0"}

    @app.post("/refunds", status_code=status.HTTP_201_CREATED)
    def create_refund(data: RefundIn) -> Refund:
        refund = Refund(refund_id=f"R-{next(ids):04d}", order_id=data.order_id, amount=data.amount)
        refunds[refund.refund_id] = refund
        return refund

    @app.get("/refunds/{refund_id}")
    def read_refund(refund_id: str) -> Refund:
        if refund_id not in refunds:
            raise HTTPException(status_code=404, detail=f"{refund_id} not found")
        return refunds[refund_id]

    return app


class TrackingNotFoundError(Exception):
    """The carrier does not know this tracking id (HTTP 404)."""


def fetch_tracking(client: httpx2.Client, tracking_id: str, attempts: int = 3) -> str:
    for attempt in range(1, attempts + 1):
        last = attempt == attempts
        try:
            response = client.get(f"/track/{tracking_id}")
        except httpx2.TransportError:
            if last:
                raise
            continue
        if response.status_code == 404:
            raise TrackingNotFoundError(tracking_id)
        if response.status_code >= 500 and not last:
            continue
        response.raise_for_status()
        return str(response.json()["status"])
    raise AssertionError("unreachable")
