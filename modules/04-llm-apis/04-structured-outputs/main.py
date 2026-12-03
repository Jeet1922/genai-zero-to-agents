"""04.04: Structured outputs: JSON mode, Pydantic-validated outputs, retry on validation failure.

Turns free-text support tickets into typed TicketTriage objects with common.llm's
generate_structured(): ask for JSON matching a schema, validate with Pydantic, and feed
validation errors back to the model for a bounded number of retries. Counts how many calls each
ticket needed, then shows the provider-native alternative (Ollama's schema-constrained format).

Run it with:
    uv run python modules/04-llm-apis/04-structured-outputs/main.py
"""

import csv
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from common import run_main
from common.config import DATA_DIR, get_settings
from common.llm import (
    ChatResponse,
    LLMProvider,
    Message,
    StructuredOutputError,
    generate_structured,
    get_provider,
)
from common.utils import banner, show, step, table

Category = Literal["shipping", "returns", "billing", "product_defect", "account", "sizing"]


class TicketTriage(BaseModel):
    category: Category
    priority: Literal["low", "medium", "high", "urgent"]
    order_id: str | None = Field(
        default=None,
        pattern=r"^HP-\d{6}$",
        description="Order id like HP-123456 if the ticket mentions one, else null",
    )
    safety_risk: bool = Field(description="True if anyone could get hurt")
    summary: str = Field(max_length=120, description="One short sentence for the agent dashboard")


class CountingProvider:
    """Wraps any provider and counts calls, without changing behavior (a decorator object)."""

    def __init__(self, inner: LLMProvider) -> None:
        self.inner, self.name, self.model, self.calls = inner, inner.name, inner.model, 0

    def chat(self, messages: Sequence[Message], **kwargs: Any) -> ChatResponse:
        self.calls += 1
        return self.inner.chat(messages, **kwargs)

    def __getattr__(self, attr: str) -> Any:  # stream, achat, astream pass straight through
        return getattr(self.inner, attr)


def sample_tickets(n: int = 6) -> list[dict[str, str]]:
    with (DATA_DIR / "support_tickets.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_cat: dict[str, dict[str, str]] = {}
    for r in rows:  # one ticket per category, so every label appears
        by_cat.setdefault(r["category"], r)
    return list(by_cat.values())[:n]


def main(provider: LLMProvider | None = None) -> None:
    banner("04.04 Structured outputs")
    llm = CountingProvider(provider or get_provider())
    show("provider / model", f"{llm.name} / {llm.model}")
    instructions = Message.system(
        "You triage support tickets for an outdoor gear store. Extract the fields exactly as specified."
    )

    step(1, "The schema the model must follow")
    schema = TicketTriage.model_json_schema()
    show("required fields", schema["required"])
    show("schema size", f"{len(str(schema))} characters, sent with every request")

    step(2, "Extract structured data from real tickets")
    rows, failures = [], 0
    for t in sample_tickets():
        before = llm.calls
        try:
            result = generate_structured(
                llm,
                [instructions, Message.user(f"{t['subject']}\n{t['body']}")],
                TicketTriage,
                max_retries=2,
            )  # type: ignore[arg-type]
            got = f"{result.category}/{result.priority}"
            rows.append(
                [
                    t["ticket_id"],
                    f"{t['category']}/{t['priority']}",
                    got,
                    result.order_id or "-",
                    result.safety_risk,
                    llm.calls - before,
                ]
            )
        except StructuredOutputError as err:
            failures += 1
            rows.append(
                [
                    t["ticket_id"],
                    f"{t['category']}/{t['priority']}",
                    "FAILED",
                    "-",
                    "-",
                    err.attempts,
                ]
            )
    table(["ticket", "label (cat/prio)", "model (cat/prio)", "order_id", "safety", "calls"], rows)
    show("tickets needing a retry", sum(1 for r in rows if isinstance(r[-1], int) and r[-1] > 1))
    show("gave up after 3 calls", failures)

    step(3, "What a retry looks like")
    print("  1. Model replies with JSON that fails validation (e.g. 'priority': 'critical').")
    print("  2. We append its reply plus the exact Pydantic error as a new user message.")
    print("  3. The model sees what was wrong and corrects it. Bounded: max_retries=2.")

    step(4, "Provider-native structured output (Ollama 'format' = JSON Schema)")
    settings = get_settings()
    if provider is None and settings.provider == "ollama":
        import ollama

        client = ollama.Client(host=settings.ollama_host)
        ticket = sample_tickets()[2]
        raw = client.chat(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": instructions.content},
                {"role": "user", "content": f"{ticket['subject']}\n{ticket['body']}"},
            ],
            format=schema,  # the server constrains generation to this schema
            options={"temperature": 0},
        )
        show("ticket", f"{ticket['subject']}")
        show("constrained output", raw.message.content[:200])
        try:
            parsed = TicketTriage.model_validate_json(raw.message.content)
            show("Pydantic validation", f"passed: {parsed.category}/{parsed.priority}")
        except ValidationError as err:
            show(
                "Pydantic validation", f"FAILED: {err.errors()[0]['loc']} {err.errors()[0]['msg']}"
            )
        print(
            "  Constrained decoding guarantees valid JSON in the right shape, not correct values:"
        )
        print("  keep validating, and keep the retry loop from step 2 for when validation fails.")
    else:
        print("  (skipped: needs the Ollama provider)")


if __name__ == "__main__":
    run_main(main)
