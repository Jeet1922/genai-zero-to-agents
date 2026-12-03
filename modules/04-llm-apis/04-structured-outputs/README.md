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

You hire a temp worker to process customer letters, and you need the results typed into your
system. If you hand them a blank page and say "write down what matters", every page comes back
different: some write a paragraph, some a list, some forget the order number. So you hand them
a form instead, with labeled boxes: category, priority, order number, safety risk, a one-line
summary. Some boxes are tick boxes with printed choices ("low / medium / high / urgent"), so
the worker cannot invent a fifth option.

Follow a form through the office. The worker fills it in and passes it to a clerk, who checks
every box against the rules: is the order number in the `HP-123456` format, is the summary
short enough? If a box is wrong, the clerk circles it, writes what is wrong next to it, and
hands it back. The worker fixes that box. If the form is still wrong after two returns, the
clerk stops sending it back and escalates it to a supervisor. In this lesson the form is a
Pydantic model, the worker is the LLM, the clerk is Pydantic validation, the circled note is
the validation error sent back as a message, and the supervisor is a `StructuredOutputError`
your code must handle.

The analogy breaks down in three places. A worker remembers the form they just filled in; the
model remembers nothing, so "handing it back" means resending the whole conversation plus the
rejected reply plus the error, and you pay for all of it again. A tick box makes an invalid
choice impossible on paper, but a model can still tick the *wrong* valid box, and the clerk
cannot catch that, because a valid form is not necessarily a correct one. And the strongest
version of tick boxes, constrained decoding, is not a printed form at all: it is the server
blocking the model from writing anything outside the allowed shape, one token at a time.

## Where You've Seen This

Ticket triage, invoice and receipt extraction, CRM updates from emails, routing decisions, and
every tool call in Module 07 are LLMs producing structured data that code consumes. Agent
frameworks wrap this same loop: Pydantic AI, LangChain's `with_structured_output`, and
provider SDK helpers.

## How It Actually Works

### The problem: text is not data

Ask a model to triage a ticket in plain text and you get something like "This looks like a
returns issue, probably low priority, order HP-207604." A person can read that. Code cannot use
it reliably: the next reply may say "Category: Returns", or put the priority first, or wrap
everything in a friendly paragraph. Parsing it with regular expressions works until the wording
changes, and the wording changes on every model update and sometimes between two identical
calls (04.03). Downstream code needs fields with known names, types, and allowed values, and it
needs to know when it did *not* get them.

### Intuition, built step by step

**Step 1: ask for JSON.** Telling the model "reply in JSON" helps, but small models still add a
sentence before the JSON, wrap it in a code fence, or forget a closing brace.

**Step 2: show the schema.** Putting the exact JSON Schema in the prompt tells the model the
field names, types, and allowed values. Now the output usually has the right shape, but nothing
forces it.

**Step 3: make the server emit only JSON.** **JSON mode** is a provider option that makes the
reply syntactically valid JSON. It knows nothing about your fields.

**Step 4: make the server emit only your schema.** **Constrained decoding** goes further: at each
decode step the server blocks every token that would make the output break the schema. The shape
is then guaranteed, to the extent the server supports the schema's features.

**Step 5: validate anyway.** None of these checks whether the values are right, and support for
schema features varies by provider. So the final step is the same as for any untrusted input:
validate at the boundary with Pydantic (01.05), and if validation fails, tell the model exactly
what failed and let it try again, a bounded number of times.

### Three mechanisms compared

| | Schema in prompt | JSON mode | Constrained decoding with a schema |
|---|---|---|---|
| how | `schema_instruction()` adds the schema as a system message | `json_mode=True`: Ollama `format="json"`, OpenAI `response_format={"type": "json_object"}`; the Anthropic adapter only appends an instruction | Ollama `format=<schema>` (step 4); OpenAI and Anthropic have their own options |
| guarantees parseable JSON | no | yes, where the provider supports it | yes |
| guarantees your fields and types | no | no | yes, for the schema features the server supports |
| guarantees correct values | no | no | no |
| portable across providers | yes | mostly | no; each provider's option and supported subset differ |
| token cost | the schema on every call (about 800 characters, roughly 200 tokens by the four-characters rule) | small | the schema is processed on every call |

`generate_structured()` in `common/llm/structured.py` combines the first two and adds
validation: it prepends `schema_instruction(schema)`, calls with `json_mode=True` at
temperature 0, and validates. Step 4 of `main.py` shows the third mechanism on its own.

### Precise definition: how constrained decoding masks tokens

Recall from 03.07 that at each decode step the model outputs one **logit** (an unnormalized
score) per token in its vocabulary, and softmax turns the logits into probabilities. Constrained
decoding inserts one step before sampling:

1. The server compiles the schema into a **grammar**: a set of rules for which strings are valid,
   tracked by a state machine as output is produced.
2. At each step, given the text so far, the grammar defines the **allowed set**: tokens that keep
   the output a valid prefix of some string the schema accepts.
3. The server sets the logit of every token outside the allowed set to −∞, which makes its
   probability exactly 0 after softmax. This is the **mask**.
4. Softmax over the remaining tokens renormalizes them so they sum to 1, and sampling (or greedy
   choice at temperature 0) proceeds as usual.

In words: the model still ranks tokens by its own preferences, but only among the tokens that
cannot break the format. Masking then renormalizing is the same as dividing each allowed token's
probability by the total probability of the allowed set.

#### Worked example: one masked step

The output so far is `{"category": "returns", "priority": "`. The schema says `priority` is one
of `low`, `medium`, `high`, `urgent`. Use a toy vocabulary of four candidate tokens and suppose
the model's probabilities, before masking, are:

| Token | Before mask | Keeps a valid prefix? | After mask | After renormalizing |
|---|---|---|---|---|
| `critical` | 0.40 | no | 0 | 0 |
| `high` | 0.30 | yes (completes `high`) | 0.30 | 0.30 / 0.60 = 0.50 |
| `med` | 0.20 | yes (prefix of `medium`) | 0.20 | 0.20 / 0.60 ≈ 0.333 |
| `low` | 0.10 | yes (completes `low`) | 0.10 | 0.10 / 0.60 ≈ 0.167 |

The allowed probability mass is 0.30 + 0.20 + 0.10 = 0.60. At temperature 0 the server picks
`high`. If it had picked `med`, the next allowed set would contain only tokens that continue
toward `medium` (such as `ium`), and after the value is complete the only allowed token is the
closing quote.

Two lessons hide in this table. The format is now guaranteed: `critical` cannot appear. But the
model's favorite answer was blocked, so the server chose its second choice, which may well be
wrong for this ticket. Constrained decoding converts a format error into a possible content
error, which is why validation and evaluation still matter.

```mermaid
flowchart LR
    C[text so far] --> G["grammar state<br/>(compiled from schema)"]
    G --> AS[allowed token set]
    C --> MOD[model forward pass]
    MOD --> LG[logits for all tokens]
    LG --> MASK["set disallowed logits to -inf"]
    AS --> MASK
    MASK --> SM[softmax and pick]
    SM --> T[next token]
    T --> C
```

*What to notice:* the model and the grammar run side by side; the grammar never chooses a token,
it only removes options.

Real servers support only part of JSON Schema in their grammars. In Run It step 4, Ollama
enforced the shape but not the `^HP-\d{6}$` pattern on `order_id`, so the model wrote
`"1234567890"` and only Pydantic caught it.

### The validate-and-retry loop

`generate_structured(provider, messages, schema, max_retries=2)` runs this algorithm:

1. Build `conversation = [system(schema_instruction(schema)), *messages]`.
2. Repeat up to `max_retries + 1` times (3 attempts by default):
   1. Call `provider.chat(conversation, json_mode=True, temperature=0)`.
   2. `extract_json()` the reply: take the contents of a code fence if there is one, then the
      text from the first `{` to the last `}`.
   3. `schema.model_validate_json(...)`. Invalid JSON and wrong values both raise
      `ValidationError`.
   4. On success, return the typed object.
   5. On failure, append two messages: the model's reply as an `assistant` message, and a `user`
      message containing the error.
3. After the last attempt, raise `StructuredOutputError` with the attempt count, the last error,
   and every raw output, so the caller can log them.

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

*What to notice:* the retry edge feeds the error back into the conversation, so each attempt is
a longer request than the one before.

#### Worked trace: one failing reply

This trace is illustrative. In the real run, every ticket validated on the first call. Take
ticket T-10001 ("Return request for Harbor Rain Shell") and suppose attempt 1 returns:

```json
{"category": "returns", "priority": "critical", "order_id": "HP-207604",
 "safety_risk": false, "summary": "Customer wants to return an unused rain shell"}
```

The JSON parses, but `critical` is not an allowed priority. Pydantic raises a `ValidationError`
whose message has this form (Pydantic also adds a final line pointing to its documentation,
omitted here):

```text
1 validation error for TicketTriage
priority
  Input should be 'low', 'medium', 'high' or 'urgent' [type=literal_error, input_value='critical', input_type=str]
```

`_retry_messages()` then appends exactly two messages, so attempt 2 sends five:

| # | Role | Content |
|---|---|---|
| 1 | system | "Reply with one JSON object that validates against this JSON Schema. Output only the JSON, with no explanation." followed by the schema |
| 2 | system | "You triage support tickets for an outdoor gear store. Extract the fields exactly as specified." |
| 3 | user | the ticket subject and body |
| 4 | assistant | the failing JSON above |
| 5 | user | "That reply was not valid. Fix it and reply with only the corrected JSON.\nValidation error:\n" followed by the Pydantic message above |

The error names the field, the allowed values, and the bad input, so the model has what it needs
to change one value. If attempt 2 returns `"priority": "high"`, validation passes and the ticket
took 2 calls. `CountingProvider` in `main.py` would show `2` in the `calls` column.

### Cost of retries

Assume each attempt fails independently with probability *p*. With `max_retries = 2`:

- Expected number of calls = 1 + *p* + *p*². (Attempt 2 happens with probability *p*, attempt 3
  with probability *p*².)
- Probability of giving up = *p*³.

| *p* | Expected calls | Give-up probability |
|---|---|---|
| 0.1 | 1 + 0.1 + 0.01 = 1.11 | 0.001 (0.1%) |
| 0.5 | 1 + 0.5 + 0.25 = 1.75 | 0.125 (12.5%) |

Each retry is also more expensive than the first call, because it resends everything plus the
rejected reply and the error. As an illustration, suppose attempt 1 sends *I* = 450 input tokens
(schema, instructions, ticket), each reply is *O* = 60 tokens, and each error message is
*E* = 80 tokens:

| Attempt | Input tokens | Output tokens |
|---|---|---|
| 1 | 450 | 60 |
| 2 | 450 + 60 + 80 = 590 | 60 |
| 3 | 590 + 60 + 80 = 730 | 60 |
| **all three** | **1,770** | **180** |

A ticket that needs all three attempts costs 1,950 tokens, about 3.8 times the 510 of a
first-try success, and roughly three times the latency. The independence assumption is also
optimistic: a model that fails on a ticket once is more likely to fail on it again, so retries
recover fewer failures than the formula suggests. Bound retries, log every
`StructuredOutputError`, and measure the retry rate (here it was 0 of 6).

### Schema design principles

Every field description and type is part of the prompt, so schema design is prompt design.

- **Closed sets as `Literal[...]`.** The allowed values appear in the schema, and constrained
  decoding can enforce them. Include an `"other"` value when inputs may not fit, or the model is
  forced into a wrong category.
- **Describe every field** with `description=`, including units and edge cases. `safety_risk`
  ("True if anyone could get hurt") was set to `True` for a returned rain shell and a late tent,
  which shows how loosely a vague definition gets applied.
- **Make absence explicit.** `order_id: str | None` plus "else null" gives the model a legal way
  to say "not mentioned". Step 4 shows that models still fill optional fields with invented
  values, so check them.
- **Constraints Pydantic can check**: `pattern=`, `max_length=`, `ge=`/`le=`. They catch bad
  values whether or not the server enforces them.
- **Flat and small.** Deep nesting and many fields cost tokens on every call and confuse small
  models. Split a large extraction into several smaller calls.
- **Order matters.** The model writes fields left to right, and each field is generated after
  the ones before it. Fields that help a decision (a short summary) can come before the decision
  (priority). Treat this as something to measure, not a rule.
- **Do not ask for what code can compute.** Counts, dates, and totals are cheaper and more
  reliable in Python.

### Why it is designed this way

- **Regular expressions over free text** break on every change of wording.
- **Trusting JSON mode alone** guarantees parsing, not fields or values.
- **Trusting constrained decoding alone** ties you to one provider's feature and its supported
  schema subset, and still lets invented values through.
- **Validation as the single source of truth** works the same on every provider, including ones
  with no JSON flag (the Anthropic adapter only adds an instruction), and on `FakeLLM` in tests.
  The retry loop turns many validation failures into successes for the price of one more call.

### Variants and related ideas

- **Tool calling** (Module 07) is structured output with a name: the model fills a JSON Schema
  for a function's arguments.
- **Library helpers** such as Pydantic AI and LangChain's `with_structured_output` wrap this same
  loop.
- **Streaming partial objects**: some clients parse incomplete JSON as it streams and update a
  UI field by field (04.03).
- **Fine-tuning** a small model on your schema (Module 13) can raise first-try validity for
  high-volume extraction.

### Failure modes and limits

- **Valid but wrong.** Priority matched the label on only 2 of 6 tickets, all of which
  validated. Validity is not accuracy; measure accuracy (12.01).
- **Invented optional values**, as with `order_id` in step 4.
- **Truncation.** A reply cut off by `max_tokens` is invalid JSON. If retries keep failing on
  long outputs, raise the cap or shrink the schema.
- **Repeated identical failures.** At temperature 0 the model may repeat the same mistake. If the
  error message does not help, the retry wastes a call; fix the schema or the prompt instead.
- **Brittle extraction.** `extract_json()` takes the first `{` to the last `}`. A reply with two
  objects, or a brace in trailing chatter, fails validation (Exercise 1 builds a stricter
  extractor).
- **When not to use it**: open-ended answers for people. Structure adds tokens and can lower the
  quality of free-form writing.

### Check your understanding

1. Before masking, the model gives `critical` 0.40, `high` 0.30, `med` 0.20, and `low` 0.10. The
   schema allows only `low`, `medium`, `high`, and `urgent`. What is the probability of `med`
   after masking?

   <details><summary>Answer</summary>

   The allowed mass is 0.30 + 0.20 + 0.10 = 0.60, so `med` becomes 0.20 / 0.60 ≈ 0.333.
   `critical` becomes 0.

   </details>

2. With `json_mode=True`, a reply parses as JSON but has `"priority": "critical"`. Which part of
   the pipeline catches it, and what does the model see next?

   <details><summary>Answer</summary>

   Pydantic validation catches it. The model next sees its own reply as an assistant message,
   followed by a user message that starts "That reply was not valid. Fix it and reply with only
   the corrected JSON." and contains the Pydantic error naming `priority` and the allowed values.

   </details>

3. Each attempt fails independently with probability 0.2 and `max_retries=2`. What are the
   expected number of calls and the probability of a `StructuredOutputError`?

   <details><summary>Answer</summary>

   Expected calls = 1 + 0.2 + 0.04 = 1.24. Give-up probability = 0.2³ = 0.008, or 0.8%.

   </details>

4. In step 4, Ollama constrained the output to the schema, yet Pydantic rejected it. Why?

   <details><summary>Answer</summary>

   The server enforced the shape but not the `order_id` pattern, and the model filled the
   optional field with an invented value. Server-side constraint support covers only part of
   JSON Schema, so validation is still required.

   </details>

5. Why does the retry message include the full validation error instead of just "try again"?

   <details><summary>Answer</summary>

   The model is stateless and does not know what was wrong. The error names the failing field,
   the allowed values, and the bad input, which gives it the information to make a targeted fix
   instead of guessing again.

   </details>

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
- **Closed sets with no escape value.** If a ticket fits no category, a `Literal` without `"other"` forces a wrong one, and constrained decoding makes that silent.
- **Treating "validated" as "correct".** Track accuracy against labels separately from the retry rate; here every ticket validated and priority still matched only 2 of 6.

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
