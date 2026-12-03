# 04.04 — Structured Outputs
> Prerequisites: [04.03](../03-streaming/README.md) | Time: 1 h | Requires: local (Ollama)
> Library versions: pydantic 2.14.4, ollama 0.6.4

## Learning Objectives

You will be able to:

1. Get JSON from an LLM with JSON mode and a schema in the prompt.
2. Validate model output with Pydantic and feed validation errors back for a bounded retry.
3. Use provider-native, schema-constrained output and say what it does and doesn't guarantee.
4. Design output schemas that are easy for models to fill correctly.

## Connecting to What You Know

Treat the model as an **unreliable upstream service** that returns loosely formatted data.
You'd never pass such data straight into your database: you validate at the boundary (01.05),
retry transient failures (01.03), and fail loudly after a bounded number of attempts.
`generate_structured()` in `common/llm/structured.py` is that pattern: schema in, validated
Pydantic object out. The validation error message doubles as the retry prompt, because the
model can read it.

## The Big Idea (Plain English)

You hand a temp worker a form with labeled boxes instead of a blank page. When they return it
with a box filled wrong ("priority: very bad"), you circle the mistake and hand it back. After
two tries you escalate instead of looping forever.

## Where You've Seen This

Ticket triage, invoice and receipt extraction, CRM updates from emails, routing decisions, and
every tool call in Module 07 are LLMs producing structured data that code consumes. Agent
frameworks wrap this same loop: Pydantic AI, LangChain's `with_structured_output`, and
provider SDK helpers.

## How It Actually Works

```mermaid
flowchart LR
    S[Pydantic model] -->|model_json_schema| P["system: reply with JSON matching schema"]
    P --> L[LLM, json_mode=True, temperature 0]
    L --> X[extract JSON]
    X --> V{"Pydantic validate"}
    V -->|ok| O[typed object]
    V -->|ValidationError| R["append reply + error as a new user message"]
    R -->|"attempt <= max_retries"| L
    R -->|exhausted| E[StructuredOutputError]
```

*What to notice:* three independent safety nets: JSON mode makes the output parse, the schema
in the prompt shapes it, and Pydantic checks it. Only validation guarantees anything.

### Designing schemas for models

- Use `Literal[...]` for closed sets of values. The enum appears in the schema, so the model sees the allowed values.
- Add `description=` to fields. It's part of the prompt (01.05).
- Make "not mentioned" explicit (`order_id: str | None`, "null if the ticket doesn't mention one"). Otherwise models invent values.
- Keep schemas flat and small. Every field costs tokens and attention, and this schema is about 800 characters on every request.

### Results

All six tickets validated on the first call (no retries needed). Category matched the label
every time. Priority matched only twice: the model rated a routine return as "high" and a
shipping delay as "urgent". Valid output isn't correct output, and the dataset's priorities
also encode business rules the model was never told (12.01 covers measuring this properly).

### Provider-native structured output

Ollama (like OpenAI and Anthropic) can **constrain decoding** to a JSON Schema: at each step the
server only allows tokens that keep the output valid against the schema (03.07). In step 4 the
output had the right shape, and yet:

```json
{"category": "account", "priority": "medium", "safety_risk": false,
 "summary": "Change email on my account", "order_id": "1234567890"}
```

The ticket mentions no order, so the model filled the optional field with a made-up value, and
the server didn't enforce the `^HP-\d{6}$` pattern. Pydantic rejected it. Constrained decoding
reduces format errors; it doesn't remove the need to validate.

## Code Walkthrough

- `TicketTriage` uses `Literal` for category and priority, a regex for `order_id`, a `bool`, and a length-limited summary.
- `CountingProvider` wraps any provider to count calls without changing behavior, and forwards everything else with `__getattr__`. That's the decorator pattern applied to an object.
- `generate_structured(llm, messages, TicketTriage, max_retries=2)` lives in `common/llm/structured.py` (about 60 lines): prepend schema instructions, call with `json_mode=True`, `extract_json`, validate, and retry with the error.
- Step 4 calls the Ollama SDK directly with `format=schema`, and catches `ValidationError` to show what still fails.

## Run It

```bash
uv run python modules/04-llm-apis/04-structured-outputs/main.py
```

Output (captured in CI with `qwen2.5:1.5b`):

```text
[Step 2] Extract structured data from real tickets
------------------------------------------------------------------------
  ticket   label (cat/prio)     model (cat/prio)     order_id   safety  calls
  -------  -------------------  -------------------  ---------  ------  -----
  T-10001  returns/low          returns/high         HP-207604  True    1
  T-10003  billing/medium       billing/medium       HP-313456  False   1
  T-10004  account/low          account/medium       -          False   1
  T-10005  shipping/medium      shipping/urgent      HP-621617  True    1
  T-10009  sizing/low           sizing/medium        -          False   1
  T-10012  product_defect/high  product_defect/high  -          True    1
  tickets needing a retry      0
  gave up after 3 calls        0

[Step 4] Provider-native structured output (Ollama 'format' = JSON Schema)
------------------------------------------------------------------------
  ticket                       Change email on my account
  constrained output           {
  "category": "account",
  "priority": "medium",
  "safety_risk": false,
  "summary": "Change email on my account",
  "order_id": "1234567890"
}
  Pydantic validation          FAILED: ('order_id',) String should match pattern '^HP-\d{6}$'
```

Also notice `safety_risk: True` for a returned rain shell and a late tent. Booleans without
clear definitions get used loosely; a description like "someone could be physically injured"
would help.

## Experiment

1. Add a precise `description` to `safety_risk` and rerun. Do the false positives go away?
2. Change `priority` to `int = Field(ge=1, le=4)`. Is the model more or less consistent than with words?
3. Set `max_retries=0` and add a field the model often gets wrong. How often does a single call fail?
4. Add the dataset's priority rules to the system prompt ("returns are low unless…"). Measure priority agreement on 30 tickets.

## Exercises

Open `exercises.py`.

1. **Easy:** `find_json_object(text)`: balanced-brace extraction that ignores braces inside strings.
2. **Medium:** `validate_reply(text, model)`: return the instance or an error naming every failing field.
3. **Hard:** `structured_call(llm, messages, model, max_retries)`: the full retry loop, tested with a scripted `FakeLLM`.

```bash
uv run pytest modules/04-llm-apis/04-structured-outputs --target=exercises
```

## Common Pitfalls

- **Trusting JSON mode or constrained decoding without validation.** Shape is guaranteed; values aren't.
- **Unbounded retries.** Each one costs a full request. Bound them and log failures.
- **Optional fields with no "null" guidance.** Models invent plausible values, as step 4 shows.
- **High temperature for extraction.** Use 0.
- **Huge schemas.** They cost tokens on every call and confuse small models. Split into steps.

## Industry Reality Check

- **Established:** Pydantic (or JSON Schema) validation of LLM output with bounded retries. Native structured-output modes on all major providers.
- **Emerging:** tighter constrained decoding that also enforces patterns and value ranges, and streaming partial objects.
- **Likely hype:** "structured outputs solved reliability." They solved *parsing*. Correctness still has to be measured (Module 12).

## Key Takeaways

- Put the schema in the request, ask for JSON at temperature 0, validate with Pydantic, and retry with the error message.
- `Literal` types, field descriptions, and explicit nulls make schemas easier to fill correctly.
- Native constrained decoding guarantees the shape; Pydantic still caught an invented order ID.
- Valid output can still be wrong: priority matched the labels on only 2 of 6 tickets.
- Bound retries and fail loudly with a typed error.

## Go Deeper

- 🛠 **Ollama: Structured outputs**, Ollama documentation (Beginner). Passing a JSON Schema as `format`. [ollama.com](https://ollama.com/blog/structured-outputs)
- 🛠 **Structured Outputs**, OpenAI documentation (Intermediate). Schema-constrained responses and their limits. [platform.openai.com](https://platform.openai.com/docs/guides/structured-outputs)
- 🛠 **Pydantic: JSON Schema**, Pydantic documentation (Intermediate). How models map to the schemas you send. [docs.pydantic.dev](https://docs.pydantic.dev/latest/concepts/json_schema/)

## Next

[04.05 — Prompt Engineering, Measured](../05-prompt-engineering/README.md)
