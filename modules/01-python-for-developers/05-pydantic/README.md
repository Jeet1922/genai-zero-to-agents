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

Picture the front desk of an office building. A guard holds a checklist with one line per item:
"ID badge number: two letters and six digits", "visit date: a real date", "host: someone on the
staff list". Every visitor goes through the same list. When something is nearly right, the guard
fixes it: you wrote the date as "3 Oct 2026" on a form that wants numbers, so the guard rewrites
it. When something is wrong, the guard doesn't stop at the first problem. They go through the
whole list and hand you a slip that says "badge number wrong, host not on staff list, unknown
field: 'parking'". Some rules involve two lines at once: "a delivery needs a loading-bay booking".
Those are checked last, once every single line has passed. A visitor who gets through receives a
building pass, and nobody inside checks them again.

That guard is **Pydantic**. The checklist is a **model**: a Python class whose typed fields
describe the data you accept. The small fixes are **coercion**, the multi-line rules are model
validators, the slip is a `ValidationError`, and the building pass is a typed Python object your
code can trust. One more feature makes the checklist valuable for AI work: you can print it and
mail it to visitors in advance. That printout is a **JSON Schema**, and in Module 04 you send it
to an LLM so it knows exactly what shape of answer to produce.

The analogy breaks down in two places. First, a guard can tell when a badge looks fake. Pydantic
cannot: it checks shape and format, never truth. A perfectly formatted refund amount can still be
the wrong amount. Second, a building pass can be revoked, but a Pydantic object is not watched
after it is created. By default, if your code later assigns a bad value to one of its fields,
nothing checks it.

## Where You've Seen This

LLMs produce text. To use a model's answer in software (to route a ticket, fill a form, or
call a function) you need data in an exact shape. Every major LLM SDK and agent framework uses
Pydantic models to describe that shape. The JSON Schema goes to the model in the prompt or the
API call, and Pydantic validates what comes back. FastAPI (01.09) uses the same models to
validate HTTP requests. Module 04.04 builds a retry loop around Pydantic validation errors.

## How It Actually Works

### The problem

A helpdesk sends your service a webhook. The body is JSON, and `json.loads` turns it into a
`dict`. Everything in that dict is `Any` as far as mypy is concerned (01.04), and nothing about
it has been checked. Consider the second payload in `main.py`:

```json
{"ticket_id": "10043", "created_at": "yesterday", "category": "complaint",
 "subject": "Hi", "customer": {"email": "not-an-email"}, "priority": "high"}
```

Without validation, this dict flows into your code. `created_at` is the string `"yesterday"`, so
the first `created_at < cutoff` comparison raises `TypeError` three functions away from where the
data entered. `category` is `"complaint"`, a value your routing table has no entry for, so the
ticket silently lands in no queue. `priority` is a field the sender invented. If you write
validation by hand, you get a long chain of `if` statements that usually stops at the first
problem, so the sender fixes one error, resends, and hits the next.

LLM output has exactly the same problem with a higher error rate. A model asked for JSON
sometimes returns a category you didn't list, a string where you wanted a boolean, or an extra
field it made up. You need one place that rejects all of that, says precisely what was wrong,
and hands the rest of your code a typed object.

### Intuition, built step by step

**Step 1: describe the data as a class.** You already write type hints (01.04). A Pydantic model
is a class that inherits from `BaseModel` and declares fields with hints:
`ticket_id: str`, `created_at: datetime`. Unlike a dataclass, the hints are *enforced* when you
create an instance.

**Step 2: add rules to single fields.** `Field(pattern=r"^T-\d{5}$")` adds a regular-expression
rule. `Field(min_length=3, max_length=120)` bounds a string's length. `Field(ge=0)` means
"greater than or equal to 0". `Literal["shipping", "returns", ...]` allows only those values.
These rules are called **constraints**.

**Step 3: convert compatible input.** JSON has strings, numbers, booleans, null, arrays, and
objects. It has no date type and no decimal type. So `"2026-10-03T14:20:00"` must become a
`datetime` and `"19.99"` must become a `Decimal`. Converting a value of one type into the declared
type, when the conversion is unambiguous, is **coercion**. Pydantic's default **lax mode** does
it; **strict mode** turns it off.

**Step 4: collect every error.** Pydantic validates every field even after one fails, and
returns all failures together in one `ValidationError`.

**Step 5: add your own rules.** A **field validator** is your function attached to one field. A
**model validator** is your function that sees the whole object, for rules that involve several
fields.

**Step 6: export the rules.** The same class can describe itself as a JSON Schema, a standard JSON
document listing fields, types, and constraints. That is the contract you give an LLM or publish
for API clients.

### Precise definitions

- A **model** is a subclass of `pydantic.BaseModel`. Each annotated attribute is a **field**.
  A field with no default is **required**.
- **Validation** is the process that takes untrusted input and either returns a model instance or
  raises `ValidationError`. You start it with `Model.model_validate(obj)` for Python objects
  (dicts) or `Model.model_validate_json(text)` for a JSON string. Calling `Model(**kwargs)` also
  validates.
- **Serialization** is the reverse: `model_dump()` returns a dict of Python objects, and
  `model_dump_json()` returns a JSON string.
- A **constraint** is a declarative rule on one field, set through `Field(...)` or a type such as
  `Literal`. Common ones: `pattern`, `min_length`, `max_length`, `ge`, `gt`, `le`, `lt`,
  `max_digits`, `decimal_places`.
- **Lax mode** (the default) accepts input of a different type when the conversion is
  well-defined, such as the string `"42"` for an `int`. **Strict mode** (`strict=True` per call,
  per field, or in `model_config`) accepts only the exact type, with one practical exception:
  when parsing JSON, ISO strings are still accepted for dates and times, because JSON has no other
  way to express them.
- A **field validator** (`@field_validator("email", mode=...)`) is a class method that receives
  one field's value. In `mode="before"` it receives the raw input and runs before type checking
  and constraints. In `mode="after"` (the default) it receives the already-typed value.
- A **model validator** (`@model_validator(mode="after")`) receives the fully built instance and
  runs only after every field has passed. Raising `ValueError` inside it becomes a validation error
  located at `<root>` (the whole object, no single field).
- `model_config = ConfigDict(...)` sets model-wide behaviour. `extra="forbid"` rejects unknown
  keys; the default, `extra="ignore"`, drops them silently. `str_strip_whitespace=True` trims
  every string field before its constraints are checked.
- A **`ValidationError`** holds a list of error dicts. Each has `loc` (the path to the field, such
  as `("customer", "email")`), `msg` (readable text), `type` (a stable code such as
  `literal_error`, `string_too_short`, `extra_forbidden`, or `value_error`), and `input`.
- A **`TypeAdapter`** applies the same validation to any type, not only models:
  `TypeAdapter(int)` or `TypeAdapter(list[Customer])`.
- **JSON Schema** is a standard vocabulary for describing JSON documents. `model_json_schema()`
  generates it from a model.

### The validation pipeline

For each field, in declaration order, Pydantic runs these stages. The validation work itself is
done by `pydantic-core`, a compiled library, which is why it is fast enough to run on every
request.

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

```mermaid
sequenceDiagram
    participant App as your code
    participant M as TicketEvent
    participant C as Customer (nested)
    App->>M: model_validate_json(text)
    M->>M: parse JSON, then validate fields in order
    M->>C: validate the "customer" object
    C-->>M: Customer instance, or errors at customer.*
    M->>M: unknown keys checked (extra="forbid")
    alt every field passed
        M->>M: run model validator refund_needs_order
        M-->>App: TicketEvent instance
    else any field failed
        M-->>App: ValidationError with all field errors
    end
```

*What to notice:* nested models are validated by the same pipeline, their errors get a longer
`loc`, and the model validator is skipped entirely if any field failed.

### Worked example by hand: payload 1, field by field

Here is `PAYLOADS[0]` from `main.py`, the valid but messy one:

```json
{"ticket_id": "T-10042", "created_at": "2026-10-03T14:20:00", "category": "billing",
 "subject": "Charged twice for order HP-207604",
 "customer": {"email": "  Ada@Example.COM ", "tier": "plus"},
 "order_id": "HP-207604", "refund_amount": "19.99", "tags": ["duplicate-charge"]}
```

Walk through `TicketEvent`'s fields in declaration order:

| Field | Raw input | Coercion decision | Constraint check | Result |
|---|---|---|---|---|
| `ticket_id` | `"T-10042"` | already a `str` | matches `^T-\d{5}$`: "T-" then 5 digits | `"T-10042"` |
| `created_at` | `"2026-10-03T14:20:00"` | lax: ISO string → `datetime` | none | `datetime(2026, 10, 3, 14, 20)` |
| `category` | `"billing"` | already a `str` | is one of the 6 literals | `"billing"` |
| `subject` | 33-character string | already a `str` | 3 ≤ 33 ≤ 120 | unchanged |
| `customer` | a JSON object | validate as `Customer` (next table) | nested | `Customer(...)` |
| `order_id` | `"HP-207604"` | already a `str` | matches `^HP-\d{6}$` | `"HP-207604"` |
| `refund_amount` | `"19.99"` (a string) | lax: string → `Decimal("19.99")` | `ge=0`: 19.99 ≥ 0; 4 digits ≤ 8; 2 decimal places ≤ 2 | `Decimal('19.99')` |
| `tags` | 1-item array | each item is a `str` | 1 ≤ `max_length=10` items | `["duplicate-charge"]` |

The nested `Customer` model runs its own pipeline on `{"email": "  Ada@Example.COM ", "tier": "plus"}`:

1. **Before validator** `lowercase_email` receives the raw string and returns `"  ada@example.com "`.
2. **Core string validation** applies `str_strip_whitespace=True` and gets `"ada@example.com"`.
3. **Constraint**: the pattern `^[^@\s]+@[^@\s]+\.[a-z]{2,}$` requires a lowercase ending after
   the last dot. `"com"` matches, so the email passes.
4. `tier` is `"plus"`, one of the three allowed literals.

Now swap step 1 to `mode="after"` (Experiment 2). The order becomes: strip to
`"Ada@Example.COM"`, then the pattern check, which fails because `"COM"` is uppercase. The
validator never runs. Order matters, and that is exactly the bug the "Validators" note below
describes.

Finally, the **model validator** `refund_needs_order` runs because every field passed. It checks
"`refund_amount` is set, so `order_id` must be set". Both are set, so it returns the instance.
The step 1 output confirms the result: `created_at type datetime`, `refund_amount Decimal('19.99')`,
and `customer.email ada@example.com`.

### Worked example by hand: payload 2 and payload 3

The same walk over `PAYLOADS[1]` produces one error per bad field:

| Field | Raw input | What fails | Error `loc` |
|---|---|---|---|
| `ticket_id` | `"10043"` | no `T-` prefix, so the pattern fails | `ticket_id` |
| `created_at` | `"yesterday"` | not a parseable date or datetime | `created_at` |
| `category` | `"complaint"` | not one of the 6 literals | `category` |
| `subject` | `"Hi"` | 2 characters, minimum is 3 | `subject` |
| `customer.email` | `"not-an-email"` | no `@`, so the pattern fails | `customer.email` |
| (unknown key) | `"priority": "high"` | `extra="forbid"` | `priority` |

`order_id`, `refund_amount`, and `tags` are missing, but they have defaults, so they are not
errors. Total: 6, which is the `error count 6` in step 2's output, listed in this same order.
The model validator did not run, because fields had already failed.

`PAYLOADS[2]` passes every field: `refund_amount` is the JSON number `120`, which lax mode turns
into `Decimal('120')` (3 digits, 0 decimal places, both within limits). Then the model validator
runs, sees a refund with `order_id` set to `None`, and raises. The error appears at `<root>`
because it belongs to the whole object, as step 3 shows.

### Lax coercion decisions you will meet

| Declared type | Input | Lax mode | Strict mode |
|---|---|---|---|
| `int` | `"42"` | `42` | error (step 4 shows both) |
| `int` | `3.0` | `3` | error |
| `int` | `3.5` | error: has a fractional part | error |
| `str` | `123` | error: v2 does not turn numbers into strings | error |
| `bool` | `"true"`, `"yes"`, `1` | `True` | error |
| `Decimal` | `"19.99"` | `Decimal("19.99")` | error in Python mode |
| `datetime` | `"2026-10-03T14:20:00"` | parsed | accepted only when parsing JSON |

The pattern: lax mode accepts a conversion only if it loses no information and has exactly one
reasonable meaning. `3.5` → `int` would lose the `.5`, so it is refused even in lax mode.

### Worked example: the JSON Schema produced

`TriageDecision.model_json_schema()` produces the following (pretty-printed here; step 7 measures
the compact `json.dumps` form at 677 characters):

```json
{
  "description": "The shape we will ask an LLM to produce in Module 04.",
  "properties": {
    "category": {
      "enum": ["shipping", "returns", "billing", "product_defect", "account", "sizing"],
      "title": "Category",
      "type": "string"
    },
    "priority": {
      "enum": ["low", "medium", "high", "urgent"],
      "title": "Priority",
      "type": "string"
    },
    "summary": {
      "description": "One sentence for the agent dashboard",
      "maxLength": 200,
      "title": "Summary",
      "type": "string"
    },
    "needs_human": {
      "description": "True if policy requires a person to respond",
      "title": "Needs Human",
      "type": "boolean"
    }
  },
  "required": ["category", "priority", "summary", "needs_human"],
  "title": "TriageDecision",
  "type": "object"
}
```

Map each part back to the Python:

| Python | JSON Schema |
|---|---|
| the class docstring | top-level `description` |
| `Literal[...]` | `enum` plus `"type": "string"` |
| `Field(max_length=200)` on a `str` | `maxLength` |
| `Field(description=...)` | the property's `description` |
| a field with no default | listed in `required` |
| field name `needs_human` | `title: "Needs Human"` |

The LLM reads this document. The `enum` lists tell it the only allowed categories, and the
`description` strings tell it what each field means. Every word you put in a docstring or
`description=` becomes part of the prompt. When the reply comes back, `model_validate_json` checks
it against the same rules, so the contract you sent and the check you run can never drift apart.

### Validators: ordering in practice

- `@field_validator("email", mode="before")` runs before core validation. In `main.py` it lowercases the email *before* the pattern check, because the pattern only allows a lowercase domain. With the default `mode="after"` the pattern would reject `ADA@EXAMPLE.COM` before the validator ever saw it. CI caught exactly this bug while the lesson was being written.
- `@model_validator(mode="after")` receives the built model and enforces rules that span fields ("a refund needs an order ID"). Raise `ValueError` with a clear message.
- `Annotated[str, Field(...)]` attaches constraints to a reusable type alias (`OrderId`), so the same rule can be used in many models.

### Why it is designed this way

- **Validate at the boundary, once.** The idea is often summarized as "parse, don't validate":
  convert untrusted input into a typed object at the edge of the system, and let the rest of the
  code accept only that type. The alternative, checking dicts wherever they are used, scatters the
  rules, repeats them, and still lets an unchecked path slip through. With a model at the
  boundary, every function behind it can rely on `created_at` being a `datetime`.
- **Schema as a class.** A separate JSON Schema file plus a validator library gives you a checked
  dict, but you still have untyped dict access everywhere, and the schema and code drift apart.
  A model is the schema, the type for mypy, and the serializer in one place.
- **Collect all errors.** API clients and LLM retry loops (04.04) fix every problem in one round
  trip if they see every problem. Failing on the first error turns six fixes into six requests.
- **Lax by default.** JSON cannot express dates or decimals, so a strict-only validator would
  reject almost every real payload. Lax mode handles the common, safe conversions, and strict mode
  is there when a conversion would hide a bug.
- **Model validators run last.** A cross-field rule like "refund needs an order" can only be
  evaluated once both fields have valid values, so Pydantic runs it only after all fields pass.

### Variants and related ideas

- **`TypeAdapter`** validates non-model types (step 5 validates a `list[Customer]` in one call).
- **`BaseSettings`** from `pydantic-settings` validates environment variables and `.env` files the
  same way. `common/config.py` uses it.
- **Discriminated unions** pick one of several models based on a tag field, such as a `"type"`
  key. LLM tool calls and agent messages use them in Modules 07 and 10.
- **`validate_assignment=True`** in `model_config` re-validates on every attribute assignment, at
  a small cost per assignment.
- **Wrap validators** (`mode="wrap"`) run around core validation and can call it, change its input,
  or catch its errors.
- **FastAPI (01.09)** uses these models to validate request bodies and to publish an OpenAPI
  document built from the same JSON Schemas.
- **Constrained decoding** on the model side (Module 04) uses the JSON Schema to restrict which
  tokens the model can produce. You still validate the result.

### Failure modes and limits

- **Valid shape, wrong content.** A `TriageDecision` with `category="billing"` passes even if the
  ticket was about shipping. Validation checks form, not truth. Module 12 covers evaluating content.
- **Surprising coercion.** In lax mode `"1"` and `"yes"` become `True` for a `bool` field, and
  `"42"` becomes `42`. If the sender's type matters (a string ID that must never be numeric), use
  strict mode for that field.
- **Silently dropped keys.** With the default `extra="ignore"`, a misspelled optional key such as
  `"refund_ammount"` is discarded without an error, and the field keeps its default.
- **Defaults are not validated.** `Field(default=-1, ge=0)` accepts `-1` as the default, because
  defaults skip validation unless you set `validate_default=True`.
- **No re-validation after creation.** `event.refund_amount = Decimal("-5")` succeeds unless the
  model sets `validate_assignment=True`.
- **Schema features an LLM API ignores.** Some provider APIs support only a subset of JSON Schema
  and may ignore keywords such as `pattern`. The model may then break a rule the schema stated, and only your
  validation catches it.
- **When not to use it:** for data that never leaves your process and is created by your own code,
  a dataclass (01.04) is lighter, and validation adds cost without adding safety.

### Check your understanding

1. Suppose you add `"refund_amount": 5` to `PAYLOADS[1]`, which has no `order_id`. Would the
   `<root>` refund error appear alongside the other six errors?

   <details><summary>Answer</summary>

   No. The model validator runs only after every field has passed. With six field errors already
   present, it is skipped, so the cross-field error appears only once the field errors are fixed.

   </details>

2. A field is `count: int`. Which of `"7"`, `7.0`, and `7.5` does lax mode accept, and which
   does strict mode accept?

   <details><summary>Answer</summary>

   Lax mode turns `"7"` and `7.0` into 7, because neither conversion loses information, and
   rejects `7.5` because the fractional part would be lost. Strict mode rejects all three: only an
   actual `int` passes.

   </details>

3. Why does the email validator in `Customer` need `mode="before"`?

   <details><summary>Answer</summary>

   The pattern allows only a lowercase ending after the dot. In `after` mode the pattern runs first
   on `"Ada@Example.COM"` and fails, so the lowercasing code never runs. In `before` mode the
   value is lowercased first, then stripped and checked.

   </details>

4. Where in the JSON Schema does `Field(description="One sentence for the agent dashboard")` end
   up, and why should you care what it says?

   <details><summary>Answer</summary>

   In `properties.summary.description`. The schema is sent to the LLM, so that text is part of the
   prompt and guides what the model writes in that field.

   </details>

5. You remove `extra="forbid"` and an LLM reply contains `"confidence": 0.9`. What happens?

   <details><summary>Answer</summary>

   With the default `extra="ignore"`, validation succeeds and the key is dropped. You lose a signal
   that the model invented a field, which is why `TicketEvent` forbids extras.

   </details>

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
- **Silently dropped fields.** The default `extra="ignore"` discards unknown keys, including misspelled ones. Use `extra="forbid"` for webhooks and LLM output.
- **Trusting defaults and later assignments.** Defaults are not validated unless `validate_default=True`, and assignments after creation are not validated unless `validate_assignment=True`.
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
