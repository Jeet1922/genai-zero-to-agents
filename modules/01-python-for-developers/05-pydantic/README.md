# 01.05 — Pydantic for Validation and Structured Data
> Prerequisites: [01.04](../04-classes-protocols-type-hints/README.md) | Time: 1 h | Requires: local
> Library versions: pydantic 2.14.4

## Learning Objectives

You will be able to:

1. Define Pydantic models with typed fields, constraints, nested models, and defaults.
2. Write field validators and model (cross-field) validators.
3. Turn a `ValidationError` into readable, per-field messages.
4. Explain lax and strict modes, and when to use each.
5. Generate a JSON Schema from a model, and say why that is central to getting structured output from LLMs.

## Connecting to What You Know

Pydantic is schema validation at the trust boundary, with the schema written as a Python
class. If you have validated request bodies against JSON Schema, used DTOs with validation
annotations, or written a deserializer that rejects bad input with field-level errors, this is
that, with less code. Type hints (01.04) aren't checked at runtime. Pydantic reads those same
hints and **does** enforce them when data enters your system.

One model gives you three things: parsing and validation (`model_validate_json`), serialization
(`model_dump_json`), and a JSON Schema (`model_json_schema`) you can publish as a contract.

## The Big Idea (Plain English)

Pydantic is the security guard at the door with a checklist. Every visitor (incoming data) is
checked: ID format right? Date makes sense? Nothing on the banned list? Visitors who mostly fit
get small fixes ("you wrote the date as text, I'll convert it"). Visitors who don't fit are
turned away with a precise list of what was wrong.

## Where You've Seen This

LLMs produce text. To use a model's answer in software (to route a ticket, fill a form, or
call a function) you need data in an exact shape. Every major LLM SDK and agent framework uses
Pydantic models to describe that shape. The JSON Schema goes to the model in the prompt or the
API call, and Pydantic validates what comes back. FastAPI (01.09) uses the same models to
validate HTTP requests. Module 04.04 builds a retry loop around Pydantic validation errors.

## How It Actually Works

### Validation pipeline

```mermaid
flowchart LR
    RAW["raw JSON / dict"] --> BEFORE["mode='before' validators<br/>(normalize raw input)"]
    BEFORE --> CORE["core validation per field<br/>type coercion + constraints"]
    CORE --> AFTER["field validators (after)"]
    AFTER --> MODEL["model validators (after)<br/>cross-field rules"]
    MODEL --> OBJ[typed model instance]
    CORE -.errors.-> ERR[ValidationError<br/>all errors collected]
    MODEL -.errors.-> ERR
```

*What to notice:* errors from every field are collected before raising, so one bad payload
reports six problems at once instead of failing on the first.

### Fields and constraints

```python
ticket_id: str = Field(pattern=r"^T-\d{5}$")
refund_amount: Decimal | None = Field(default=None, ge=0, max_digits=8, decimal_places=2)
category: Literal["shipping", "returns", ...]
tags: list[str] = Field(default_factory=list, max_length=10)
```

`Annotated[str, Field(...)]` attaches constraints to a reusable type alias (`OrderId`).
`ConfigDict(extra="forbid")` rejects unknown keys. That's useful for webhooks, and for LLM
output where invented fields are a warning sign. `str_strip_whitespace=True` trims every
string field.

### Coercion: lax vs. strict

By default (lax mode) Pydantic converts compatible input: the string `"19.99"` becomes
`Decimal("19.99")` and an ISO timestamp string becomes a `datetime`. That's what you want for
JSON, which has no date or decimal types. Strict mode (`strict=True`, per call, per field, or
per model) rejects any type mismatch. Use it when coercion would hide a real bug, for example
when a string ID must never be accepted as an integer.

### Validators

- `@field_validator("email", mode="before")` runs before core validation. In `main.py` it lowercases the email *before* the pattern check, because the pattern only allows a lowercase domain. With the default `mode="after"` the pattern would reject `ADA@EXAMPLE.COM` before the validator ever saw it. CI caught exactly this bug while the lesson was being written.
- `@model_validator(mode="after")` receives the built model and enforces rules that span fields ("a refund needs an order ID"). Raise `ValueError` with a clear message.

### JSON Schema and LLMs

`TriageDecision.model_json_schema()` produces a standard JSON Schema document (677 characters
here) that lists required fields, enum values, lengths, and descriptions. In Module 04 that
schema goes to the model with the request ("reply with JSON matching this schema"), and the
reply goes through `TriageDecision.model_validate_json(...)`. The `description=` you write on
each field is read by the model, so it is part of your prompt.

## Code Walkthrough

- `PAYLOADS[0]` is valid but messy: padded uppercase email, numeric strings. Step 1 shows the coerced, normalized result.
- `PAYLOADS[1]` has six independent problems, including an extra `priority` key that `extra="forbid"` rejects. `explain()` flattens `err.errors()` (a list of dicts with `loc`, `msg`, and `type`) into `field.path: message` lines.
- `PAYLOADS[2]` passes every field check but fails the model validator.
- `TypeAdapter(list[Customer])` validates types that aren't models, here a whole list in one call.
- Step 7 prints the schema's required fields and per-field rules, then validates an LLM-style JSON reply.

## Run It

```bash
uv run python modules/01-python-for-developers/05-pydantic/main.py
```

Output (captured in CI):

```text
[Step 1] Validate and coerce a good payload
------------------------------------------------------------------------
  created_at type              datetime
  refund_amount                Decimal('19.99')
  customer.email (stripped, lowered) ada@example.com
  model_dump(include=...)      {'ticket_id': 'T-10042', 'category': 'billing'}

[Step 2] A bad payload: every problem is reported at once
------------------------------------------------------------------------
  error count                  6
    - ticket_id: String should match pattern '^T-\d{5}$'
    - created_at: Input should be a valid datetime or date, input is too short
    - category: Input should be 'shipping', 'returns', 'billing', 'product_defect', 'account' or 'sizing'
    - subject: String should have at least 3 characters
    - customer.email: String should match pattern '^[^@\s]+@[^@\s]+\.[a-z]{2,}$'
    - priority: Extra inputs are not permitted

[Step 3] Cross-field validation with a model validator
------------------------------------------------------------------------
    - <root>: Value error, refund_amount requires order_id

[Step 4] Lax (default) vs. strict mode
------------------------------------------------------------------------
  lax int from '42'            42
  strict int from '42'         <root>: Input should be a valid integer

[Step 5] Validate a whole batch with TypeAdapter
------------------------------------------------------------------------
  customers                    ['kim@example.com (standard)', 'ola@example.net (pro)']

[Step 6] Serialize back to JSON
------------------------------------------------------------------------
  model_dump_json(exclude_none) {"ticket_id":"T-10042","created_at":"2026-10-03T14:20:00","category":"billing","subject":"...

[Step 7] JSON Schema: the contract we will give an LLM
------------------------------------------------------------------------
  schema size                  677 characters of JSON
  required                     ['category', 'priority', 'summary', 'needs_human']
    category                   ['shipping', 'returns', 'billing', 'product_defect', 'account', 'sizing']
    priority                   ['low', 'medium', 'high', 'urgent']
    summary                    {'maxLength': 200, 'type': 'string'}
    needs_human                {'type': 'boolean'}
  validated LLM-style reply    category='billing' priority='high' summary='Duplicate charge.' needs_human=True
```

## Experiment

1. Remove `extra="forbid"` from `TicketEvent` and rerun step 2. Where did the `priority` field go?
2. Change the email validator back to `mode="after"` and rerun step 1. Read the error and explain the ordering.
3. Add `model_config = ConfigDict(strict=True)` to `TicketEvent`. Which fields in `PAYLOADS[0]` now fail, and why does `created_at` still pass when you parse JSON? (Hint: in JSON mode, strict mode still accepts ISO strings for datetimes.)
4. Print `json.dumps(TriageDecision.model_json_schema(), indent=2)`. If you were the LLM, which parts would guide your answer?

## Exercises

Open `exercises.py`.

1. **Easy:** `ShippingAddress`: string stripping, a postal-code pattern, and an uppercase country code with a `before` validator.
2. **Medium:** `RefundRequest`: `Decimal` constraints plus a cross-field rule.
3. **Hard:** `parse_jsonl(text, model)`: validate a JSON Lines file, collecting every error with its line number. This is how you check a batch of LLM outputs.

```bash
uv run pytest modules/01-python-for-developers/05-pydantic --target=exercises
```

## Common Pitfalls

- **Validator order.** `after` field validators run after constraints. Normalize input with `mode="before"`.
- **Silent coercion.** Lax mode turns `"1"` into `1` and `1` into `True` for `bool` fields. Use strict mode where that would hide bugs.
- **Floats for money.** Use `Decimal`, which Pydantic validates with `max_digits` and `decimal_places`.
- **Using `model_dump()` for JSON.** `model_dump()` returns Python objects (`datetime`, `Decimal`). Use `model_dump_json()` or `model_dump(mode="json")` when you need JSON-safe data.
- **Pydantic v1 tutorials.** v1 used `@validator`, `.dict()`, `.parse_obj()`, and `class Config`. In v2 these are `@field_validator`, `.model_dump()`, `.model_validate()`, and `model_config`.

## Industry Reality Check

- **Established:** Pydantic for API validation and for describing structured LLM output. The OpenAI, Anthropic, MCP, and LangChain SDKs and most agent frameworks build on it.
- **Emerging:** constrained decoding, where the model server forces output to match a JSON Schema token by token. It makes invalid JSON rare, but you still validate business rules like "refund ≤ order total" in your own code.
- **Likely hype:** "structured outputs mean LLM data is now trustworthy." A schema-valid answer can still be wrong. Validation checks the shape, not the truth. Module 12 covers evaluating content.

## Key Takeaways

- Pydantic models validate data at runtime using your type hints, and collect every error at once.
- Use `Field(...)` constraints for single fields, `field_validator` for custom field rules, and `model_validator` for cross-field rules.
- Lax mode coerces compatible input; strict mode rejects type mismatches.
- `model_json_schema()` turns a model into a contract you can give to an LLM, and `model_validate_json()` checks the reply.
- In v2 the methods are `model_validate`, `model_dump`, and `model_json_schema`; ignore v1 examples.

## Go Deeper

- 🛠 **Pydantic: Models**, Pydantic documentation (Beginner). Defining, validating, and serializing models in v2. [docs.pydantic.dev](https://docs.pydantic.dev/latest/concepts/models/)
- 🛠 **Pydantic: Validators**, Pydantic documentation (Intermediate). Before, after, wrap, and model validators, and when each runs. [docs.pydantic.dev](https://docs.pydantic.dev/latest/concepts/validators/)
- 🛠 **Pydantic: JSON Schema**, Pydantic documentation (Intermediate). How models map to JSON Schema, and how to customize it. [docs.pydantic.dev](https://docs.pydantic.dev/latest/concepts/json_schema/)
- 🛠 **Understanding JSON Schema**, JSON Schema project (Beginner). The schema language your models compile to, and that LLM APIs accept. [json-schema.org](https://json-schema.org/understanding-json-schema)

## Next

[01.06 — Packaging, Modules, pyproject.toml, uv, and Virtual Environments](../06-packaging-and-environments/README.md)
