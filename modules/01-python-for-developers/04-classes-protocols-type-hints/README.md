# 01.04 — Classes, Dataclasses, Protocols, Type Hints, and mypy
> Prerequisites: [01.03](../03-functions-decorators-context-managers/README.md) | Time: 1 h 15 min | Requires: local
> Library versions: Python 3.12, mypy 2.4

## Learning Objectives

You will be able to:

1. Write classes with properties, class methods, and special ("dunder") methods.
2. Replace boilerplate classes with `@dataclass`, including frozen, ordered, and validated variants.
3. Use `IntEnum` and `StrEnum` for closed sets of values.
4. Define a `Protocol` (structural interface) and write code that depends on it instead of a concrete class.
5. Add type hints and run mypy to catch errors before runtime.

## Connecting to What You Know

- A `Protocol` is an interface that classes satisfy **by shape**, not by declaration. Any class with the right methods conforms, without `implements` or inheritance. This is structural typing, checked by mypy at analysis time (and optionally at runtime with `@runtime_checkable`). It is the cleanest way to do dependency injection in Python, and `common/llm` is built on it: `OllamaProvider`, `OpenAIProvider`, and `FakeLLM` share no base class, yet all satisfy `LLMProvider`.
- A `@dataclass` generates the constructor, `repr`, equality, and optionally ordering and immutability from field declarations, like a record type or a value object.
- Type hints are **not enforced at runtime**. They're metadata that tools (mypy, editors, Pydantic) read. Think of them as compile-time contracts that you choose to check in CI.

## The Big Idea (Plain English)

A Protocol is a job description. "Must be able to send a message to a recipient." Anyone who
can do that gets the job, whether they're an email system, a pager, or a chat bot, and they
don't need to belong to a particular agency. A dataclass is a pre-printed form: you list the
fields and get the paperwork for free.

## Where You've Seen This

GenAI code lives on interfaces. Swapping a local model for a cloud model, a vector database for
an in-memory index in tests, or one embedding model for another all work because the code
depends on a small interface. The LLM provider abstraction in Module 04 is a `Protocol`, and
tests swap in a fake with the same shape. Agent frameworks describe tools, messages, and state
with dataclasses or Pydantic models (01.05).

## How It Actually Works

### Classes

- `__init__` initializes the instance; `self` is passed explicitly as the first parameter.
- `@property` exposes a computed value as an attribute (`ticket.hours_open`).
- `@classmethod` receives the class (`cls`) and is the idiom for alternative constructors such as `from_row`. `@staticmethod` receives neither the class nor an instance.
- Dunder methods hook into the language: `__repr__` (debug text), `__eq__` (`==`), `__lt__` (`<`, sorting), `__hash__` (dict keys), `__len__`, `__iter__`, `__enter__`/`__exit__` (01.03).
- Python has no `private`. A leading underscore (`_cache`) means "internal, don't touch" by convention.

### Dataclasses

| Option | Effect |
|---|---|
| `@dataclass` | generates `__init__`, `__repr__`, `__eq__` |
| `order=True` | adds `<`, `<=`, `>`, `>=` by comparing fields in declaration order |
| `frozen=True` | assignment raises `FrozenInstanceError`; instances become hashable |
| `slots=True` | smaller instances, no accidental new attributes |
| `field(default_factory=list)` | a fresh default per instance (the 01.01 trap, solved) |
| `field(compare=False)` | excluded from equality and ordering |
| `__post_init__` | your validation runs after the generated `__init__` |

In `Ticket`, `priority` and `created_at` are declared first and every other field has
`compare=False`, so `sorted(tickets)` orders by priority, then by time.

### Enums

`IntEnum` members compare as integers (`Priority.HIGH > Priority.MEDIUM`). `StrEnum` members
*are* strings, so they serialize to JSON without conversion. Both catch typos: `Priority["URGNT"]`
raises `KeyError`, where a bare string would flow through silently.

### Protocols, step by step

```mermaid
classDiagram
    class Notifier {
        <<Protocol>>
        +send(recipient: str, message: str) bool
    }
    class EmailNotifier {
        +outbox: list
        +send(recipient, message) bool
    }
    class PagerNotifier {
        +on_call: str
        +send(recipient, message) bool
    }
    Notifier <.. EmailNotifier : satisfies by shape
    Notifier <.. PagerNotifier : satisfies by shape
    class escalate {
        <<function>>
        escalate(ticket, notifiers: list[Notifier]) int
    }
    escalate --> Notifier : depends on
```

*What to notice:* the dotted arrows aren't inheritance. Neither class mentions `Notifier`.
`escalate` depends only on the Protocol, so tests can pass any object with a matching `send`.

`@runtime_checkable` lets `isinstance(x, Notifier)` work at runtime, but it only checks that the
method *names* exist, not their signatures. mypy checks the signatures.

### Type hints and mypy

| Hint | Meaning |
|---|---|
| `list[str]`, `dict[str, int]`, `tuple[int, ...]` | built-in generics |
| `str \| None` | optional value |
| `Literal["low", "high"]` | only these exact values |
| `Callable[[str], bool]` | a function from str to bool |
| `def first[T](items: list[T]) -> T` | a generic function (3.12 syntax) |

mypy reads the hints and reports mismatches without running the code. This repo runs
`mypy --strict` on `common/` in CI. Step 6 type-checks a snippet where `SmsNotifier.send` has
the wrong signature. mypy reports exactly which member conflicts, a mistake that would
otherwise only show up when the pager failed in production.

## Code Walkthrough

- `PlainTicket` shows the hand-written version: an `__init__`, a property, a classmethod, `__repr__`, and `__eq__` (which returns `NotImplemented` for foreign types so Python can try the other operand).
- `Ticket` is the dataclass version. `__post_init__` rejects IDs that don't start with `T-`. `tags` uses `default_factory`.
- `SLA` is frozen and slotted, so it can be a dict key (step 3).
- `escalate()` sums booleans: `True` counts as 1 because `bool` is a subclass of `int`.
- `run_mypy()` writes the snippet to a temporary file, points mypy at an empty config (so the repo's own settings don't apply), and calls `mypy.api.run`.

## Run It

```bash
uv run python modules/01-python-for-developers/04-classes-protocols-type-hints/main.py
```

Output (captured in CI; trimmed):

```text
[Step 2] Dataclasses generate the boilerplate; order=True enables sorting
------------------------------------------------------------------------
  T-10035                      URGENT  10-02 11:00  Safety issue with Ember Camp Stove
  T-10002                      URGENT  10-01 08:00  Charged twice for order HP-207604
  T-10022                      HIGH    10-01 16:00  Seam leaking
  T-10031                      LOW     10-02 09:00  Sizing advice for Summit 45L Pack
  ...
  __post_init__ validation     ticket_id must start with 'T-', got '10001'

[Step 3] Frozen dataclasses are immutable and hashable
------------------------------------------------------------------------
  assignment to frozen field   FrozenInstanceError
  SLA as dict key              page on-call
...
[Step 5] Protocols: structural typing (the pattern behind common/llm)
------------------------------------------------------------------------
  notifiers that accepted      2
  email outbox                 [('oncall@harborpine.example', '[URGENT] T-10035: Safety issue with Ember Camp Stove')]
  isinstance(pager, Notifier)  True
  isinstance('text', Notifier) False

[Step 6] mypy catches type errors before the code runs
------------------------------------------------------------------------
  snippet.py:14: error: Argument 1 to "escalate" has incompatible type "SmsNotifier"; expected "Notifier"  [arg-type]
  snippet.py:14: note: Following member(s) of "SmsNotifier" have conflicts:
  snippet.py:14: note:     Expected:
  snippet.py:14: note:         def send(self, recipient: str, message: str) -> bool
  snippet.py:14: note:     Got:
  snippet.py:14: note:         def send(self, phone: str) -> bool
  snippet.py:15: error: Incompatible types in assignment (expression has type "str", variable has type "int")  [assignment]
```

## Experiment

1. Remove `compare=False` from `ticket_id` and move it to be the first field. How does sorting change?
2. Run `uv run mypy --strict` on `exercises.py` before and after you solve the exercises. Which errors go away?
3. Read `common/llm/base.py`. List the methods of `LLMProvider`, then find the same methods in `common/llm/fake.py`. Does `FakeLLM` inherit from anything?
4. Make `SLA` non-frozen and try to use it as a dict key. What error do you get, and why?

## Exercises

Open `exercises.py`.

1. **Easy:** `Money`: a frozen dataclass with currency validation, `+`, and formatting (using `Decimal`, never `float`, for money).
2. **Medium:** `KeywordClassifier`: implement a `Classifier` Protocol without inheriting from it.
3. **Hard:** `accuracy(classifier, labeled)`: evaluate *any* object that has a matching `classify` method. Module 04.05 uses the same shape to compare prompts.

```bash
uv run pytest modules/01-python-for-developers/04-classes-protocols-type-hints --target=exercises
```

## Common Pitfalls

- **Expecting hints to be enforced at runtime.** `def f(x: int)` happily accepts `"5"`. Use mypy in CI, and Pydantic (01.05) at trust boundaries.
- **Mutable class attributes.** `class A: items = []` is shared by every instance. Use `field(default_factory=list)` or set it in `__init__`.
- **Trusting `isinstance` with runtime Protocols.** It checks method names only, not signatures.
- **Floats for money.** `0.1 + 0.2 != 0.3`. Use `Decimal`, or integer cents.
- **Overusing inheritance.** Composition plus Protocols is usually simpler and easier to test.

## Industry Reality Check

- **Established:** type hints with mypy or pyright in CI, dataclasses for internal records, and Pydantic at boundaries. Most serious Python codebases, including every major AI SDK, are fully typed.
- **Emerging:** faster type checkers built in compiled languages, and stricter typing of AI framework APIs. Type checking is getting quicker and more common.
- **Likely hype:** "types make Python as safe as a compiled language." Hints are optional, can be bypassed with `Any`, and aren't checked at runtime. Treat them as a strong linter, not a guarantee.

## Key Takeaways

- Dataclasses remove boilerplate. `frozen`, `order`, `slots`, and `default_factory` cover most needs.
- Enums replace magic strings and integers with checked values.
- Protocols are structural interfaces: depend on them, and inject any implementation with the right shape.
- Type hints are metadata. mypy checks them statically and Python ignores them at runtime.
- `common/llm` uses exactly these tools to make LLM providers interchangeable.

## Go Deeper

- 🛠 **dataclasses**, Python documentation (Intermediate). Every option, with examples. [docs.python.org](https://docs.python.org/3.12/library/dataclasses.html)
- 📄 **PEP 544: Protocols: Structural subtyping** (Advanced). The design of Protocols, and why structural typing fits Python. [peps.python.org](https://peps.python.org/pep-0544/)
- 🛠 **mypy: Type hints cheat sheet**, mypy documentation (Beginner). One page of every common annotation. [mypy.readthedocs.io](https://mypy.readthedocs.io/en/stable/cheat_sheet_py3.html)
- 🛠 **enum HOWTO**, Python documentation (Intermediate). `IntEnum`, `StrEnum`, flags, and pitfalls. [docs.python.org](https://docs.python.org/3.12/howto/enum.html)

## Next

[01.05 — Pydantic for Validation and Structured Data](../05-pydantic/README.md)
