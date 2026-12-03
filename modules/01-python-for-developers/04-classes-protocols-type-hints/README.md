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

Think of a hospital that needs someone on call overnight. It doesn't post "must be employed by
one particular staffing agency". It posts a job description: "must answer a page within five
minutes and be able to admit a patient". Anyone who can do those two things can fill the shift:
a staff doctor, a locum, a resident. Nobody has to join an agency first. The hospital checks the
skills, not the employer. That job description is a **Protocol**: a list of the methods an
object must have, with no requirement about where the object came from.

Now take the paperwork for each shift. The hospital doesn't make every doctor design their own
form. It hands out a pre-printed one with boxes for name, shift start, and ward. You fill in the
boxes, and the copying, filing, and "are these two forms the same?" checks follow standard rules.
That pre-printed form is a **dataclass**: you list the fields once, and Python prints the
constructor, the readable summary, and the comparison rules for you. A *frozen* form is one
written in ink: once filed, nobody can change a box, which is why it is safe to use as a label in
a filing cabinet. A **type hint** is the small print on each box ("date, DD-MM"): it tells readers
what belongs there, and a reviewer (mypy) can check every form before it is filed.

The analogy breaks down in three places. First, a hospital interviews people at the door, but
Python never checks a Protocol while the program runs unless you ask it to; normally only the
reviewer (mypy) reads the job description, and the program just calls the method. Second, small
print on a paper form stops nobody from writing the wrong thing in a box, and the same is true in
Python: hints are not enforced at runtime. Third, a job description can say "must be careful",
but a Protocol can only describe method names and argument types, never behaviour. An object can
have the right `send` method and still do the wrong thing.

## Where You've Seen This

GenAI code lives on interfaces. Swapping a local model for a cloud model, a vector database for
an in-memory index in tests, or one embedding model for another all work because the code
depends on a small interface. The LLM provider abstraction in Module 04 is a `Protocol`, and
tests swap in a fake with the same shape. Agent frameworks describe tools, messages, and state
with dataclasses or Pydantic models (01.05).

## How It Actually Works

### The problem

Look at `PlainTicket` in `main.py`. It has three fields, and each field name appears four times:
as an `__init__` parameter, in the assignment `self.x = x`, in `__repr__`, and in `__eq__`. Add a
fourth field and you must remember to update four places. Forget `__eq__` and two tickets with
identical data compare unequal, because the default `==` compares object identity. Nothing warns
you. The bug shows up later as a duplicate row in a report.

The second problem is coupling. Suppose `escalate()` were written against `EmailNotifier`
directly. To test it you would need to send email, or patch the email class. To add a pager you
would need a shared base class, and if the pager class comes from a third-party SDK you cannot
make it inherit from your base class at all.

The third problem is late errors. `SmsNotifier.send(self, phone)` in step 6 takes one argument,
but `escalate` calls `send(recipient, message)` with two. Without a checker, that `TypeError`
happens only when an urgent ticket actually escalates, probably at night. Step 6 shows mypy
reporting the same mistake before the code runs.

This lesson's tools answer those three problems: dataclasses remove the repetition, Protocols
remove the coupling, and type hints plus mypy move the errors into CI.

### Intuition, built step by step

**Step 1: a class is a namespace plus a factory.** `class Ticket:` creates an object that holds
functions and shared values. Calling `Ticket(...)` creates an **instance**, a separate object
with its own `__dict__` of **instance attributes**. When you write `ticket.subject`, Python looks
in the instance first, then in the class. A **method** is a function stored on the class;
`ticket.close()` is shorthand for `Ticket.close(ticket)`, which is why `self` is written
explicitly.

**Step 2: operators are method calls.** `a == b` runs `a.__eq__(b)`. `a < b` runs `a.__lt__(b)`.
`sorted(items)` uses only `<`. `hash(a)`, which dicts and sets call on every key, runs
`a.__hash__()`. Methods with double-underscore names like these are called **dunder methods**,
and they are how your class plugs into built-in syntax. If `__eq__` returns the special value
`NotImplemented`, Python tries the other operand's method and then falls back to an identity check.

**Step 3: for record-like classes, these methods are mechanical.** `__init__` assigns each field,
`__repr__` prints each field, and `__eq__` compares each field. A machine can write them if it
knows the list of fields. Python already records that list: every annotated name in a class body
(`priority: Priority`) is stored, in order, in the class's `__annotations__` dict. The
`@dataclass` decorator reads that dict and writes the methods.

**Step 4: calling a method is a lookup by name.** When `escalate` runs `n.send(...)`, Python does
not check what class `n` is. It looks up an attribute called `send` and calls it. This is
**duck typing**: if an object has the method you need, you can use it. Duck typing already makes
`EmailNotifier` and `PagerNotifier` interchangeable at runtime. What it lacks is a written
contract that a tool can check before runtime.

**Step 5: write the contract down.** A Protocol is that written contract: a class body that lists
the required methods and their signatures. It adds nothing at runtime unless you ask for
`@runtime_checkable`. Its job is to let mypy check, at every call site, that the object you pass
has the right shape.

**Step 6: annotations are data, not checks.** `def send(self, recipient: str) -> bool` stores
`{"recipient": str, "return": bool}` in `send.__annotations__`. The interpreter never looks at it
again. mypy, your editor, dataclasses (which read annotations to find fields), and Pydantic
(01.05, which uses them to validate) are the readers.

### Precise definitions

- A **field** is one annotated class attribute that a dataclass manages.
  `dataclasses.fields(Ticket)` returns them in declaration order, each with its name, type,
  default, and flags such as `compare`.
- A **dataclass** is a normal class that the `@dataclass` decorator modified once, when the class
  was created. The decorator builds the source text of each method, compiles it, and attaches it to
  the class. After that the class is ordinary: no hidden base class and no per-call reflection, so
  the generated methods run as fast as hand-written ones.
- A **property** (`@property`) is a method that is read like an attribute, so `ticket.hours_open`
  runs code without parentheses. A **class method** (`@classmethod`) receives the class as `cls`
  instead of an instance, and is the idiom for alternative constructors such as `from_row`.
  A `@staticmethod` receives neither.
- An **enum** is a class whose members are a fixed set of named constants. `IntEnum` members are
  also `int`s, and `StrEnum` members are also `str`s.
- **Nominal typing** means a type is compatible with an interface only if it *declares* that it
  is, by inheriting from it. **Structural typing** means a type is compatible if it *has the
  required members* with compatible types, whatever it inherits from.
- A **Protocol** is a class that inherits from `typing.Protocol` and whose method signatures
  define a structural type. A class `X` is compatible with Protocol `P` when, for every member of
  `P`, `X` has a member of the same name whose signature accepts the same arguments and returns a
  compatible type.
- A **static type checker** such as mypy reads the hints and the code, without running it, and
  reports places where they disagree. **Gradual typing** means unannotated code and the special
  type `Any` are accepted without checks, so a codebase can add hints one module at a time.
- Python has no `private`. A leading underscore (`_cache`) means "internal, don't touch" by
  convention only.

The rules `@dataclass` follows when it generates methods:

| Method | Generated when | What it does |
|---|---|---|
| `__init__` | always (unless `init=False`) | one parameter per field, in declaration order; then calls `__post_init__` if you defined it |
| `__repr__` | always (unless `repr=False`) | `ClassName(field=value, ...)` for every field |
| `__eq__` | always (unless `eq=False`) | if `other` has exactly the same class, compares the tuples of fields with `compare=True`; otherwise returns `NotImplemented` |
| `__lt__`, `__le__`, `__gt__`, `__ge__` | `order=True` | the same tuple comparison with `<`, `<=`, `>`, `>=` |
| `__hash__` from the fields | `frozen=True` and `eq=True` | hash of the tuple of compared fields |
| `__hash__ = None` | `eq=True` and not frozen | instances are unhashable, so they can't be dict keys or set members |
| a `__setattr__` that raises | `frozen=True` | any assignment raises `FrozenInstanceError` |

And the options you set per class or per field:

| Option | Effect |
|---|---|
| `@dataclass` | generates `__init__`, `__repr__`, `__eq__` |
| `order=True` | adds `<`, `<=`, `>`, `>=` by comparing fields in declaration order |
| `frozen=True` | assignment raises `FrozenInstanceError`; instances become hashable |
| `slots=True` | smaller instances, no accidental new attributes |
| `field(default_factory=list)` | a fresh default per instance (the 01.01 trap, solved) |
| `field(compare=False)` | excluded from equality and ordering |
| `__post_init__` | your validation runs after the generated `__init__` |

Tuple comparison, which the generated `__eq__` and `__lt__` rely on, is **lexicographic**: compare
the first elements; if they differ, that decides the result; if they are equal, move to the second
element, and so on. It is the rule a dictionary uses to order words letter by letter.

### Worked example by hand: what `@dataclass(order=True)` builds for `Ticket`

`Ticket` declares six fields. Only `priority` and `created_at` keep the default `compare=True`:

| # | Field | Default | `compare` |
|---|---|---|---|
| 1 | `priority` | none | True |
| 2 | `created_at` | none | True |
| 3 | `ticket_id` | none | False |
| 4 | `subject` | none | False |
| 5 | `channel` | `Channel.EMAIL` | False |
| 6 | `tags` | `default_factory=list` | False |

From that table the decorator produces methods equivalent to the following. This is simplified,
and `_FACTORY` stands for the internal marker the real code uses for "no value passed".

```python
def __init__(self, priority, created_at, ticket_id, subject, channel=Channel.EMAIL, tags=_FACTORY):
    self.priority = priority
    self.created_at = created_at
    self.ticket_id = ticket_id
    self.subject = subject
    self.channel = channel
    self.tags = list() if tags is _FACTORY else tags  # a NEW list per instance
    self.__post_init__()  # your "T-" prefix check


def __eq__(self, other):
    if other.__class__ is self.__class__:
        return (self.priority, self.created_at) == (other.priority, other.created_at)
    return NotImplemented


def __lt__(self, other):
    if other.__class__ is self.__class__:
        return (self.priority, self.created_at) < (other.priority, other.created_at)
    return NotImplemented


__hash__ = None  # eq=True and not frozen: unhashable
```

Now take the four tickets from step 2. `Priority` is an `IntEnum`, so `URGENT` compares as 4,
`HIGH` as 3, and `LOW` as 1. The comparison key of each ticket is the tuple of its compared
fields:

| Name | ticket_id | Key `(priority, created_at)` |
|---|---|---|
| a | T-10035 | (4, 10-02 11:00) |
| b | T-10002 | (4, 10-01 08:00) |
| c | T-10022 | (3, 10-01 16:00) |
| d | T-10031 | (1, 10-02 09:00) |

Trace three comparisons the sort makes:

1. `a < b`: the first elements, 4 and 4, are equal, so move on. Is 10-02 11:00 earlier than
   10-01 08:00? No. Result: `False`.
2. `b < a`: 4 equals 4; 10-01 08:00 is earlier than 10-02 11:00. Result: `True`.
3. `c < a`: 3 < 4 decides it immediately, and `created_at` is never read. Result: `True`.

So ascending order is d (1), c (3), b (4, earlier), a (4, later). `sorted(tickets, reverse=True)`
flips that to a, b, c, d: T-10035, T-10002, T-10022, T-10031. That is exactly the order in the
"Run It" output for step 2. `ticket_id`, `subject`, `channel`, and `tags` played no part.

Equality uses the same key, which has a surprising consequence. Build
`x = Ticket(Priority.HIGH, datetime(2026, 10, 1, 16), "T-99999", "Other")`. Then `x == c` is
`True`: both keys are `(3, 10-01 16:00)`, and the different IDs are excluded from comparison.
`compare=False` affects equality as well as sorting.

Now the frozen `SLA`. `frozen=True` with the default `eq=True` generates a `__hash__` that returns
`hash((self.priority, self.first_response_minutes))`. In step 3:

1. `targets = {SLA(URGENT, 30): "page on-call", SLA(LOW, 480): "queue"}` stores each key under the
   hash of its field tuple.
2. `targets[SLA(Priority.URGENT, 30)]` builds a *new* instance. Its hash is the hash of
   `(URGENT, 30)`, the same value as the stored key.
3. The dict then checks `==`. The tuples `(4, 30)` and `(4, 30)` are equal, so the lookup returns
   `"page on-call"`, as the output shows.

If `SLA` were not frozen, `__hash__` would be `None` and building `targets` would raise
`TypeError: unhashable type: 'SLA'` (Experiment 4).

### Worked example by hand: how mypy checks a Protocol

mypy compares member by member. For a call `escalate(ticket, [email, pager])`, and for the step 6
snippet:

| Required by `Notifier` | `EmailNotifier` has | `PagerNotifier` has | `SmsNotifier` (step 6) has |
|---|---|---|---|
| `send(self, recipient: str, message: str) -> bool` | same signature: compatible | same signature: compatible | `send(self, phone: str) -> bool`: one parameter short, **incompatible** |

The `SmsNotifier` column is the error printed in step 6, including the "Expected / Got" lines.
The second error in step 6 (`minutes: int = "ninety"`) is a plain assignment check: the declared
type is `int` and the value is a `str`.

At runtime, `escalate` with `email` and `pager` evaluates `email.send(...)` (appends to the outbox,
returns `True`) and `pager.send(...)` (returns `recipient == self.on_call`, which is `True` because
`main.py` sets `on_call` to the same address). `sum` over `[True, True]` is 2, because `bool` is a
subclass of `int` and `True` counts as 1. The output shows `notifiers that accepted 2`.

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

```mermaid
flowchart LR
    SRC["source code with hints"] --> MYPY["mypy in CI (code not executed)"]
    MYPY -->|mismatch| ERR["error report, build fails"]
    MYPY -->|ok| RUN["python runs the code"]
    RUN --> IGN["hints sit in __annotations__,<br/>unchecked"]
    IGN --> RT["libraries that choose to read them:<br/>dataclasses, Pydantic, runtime_checkable"]
```

*What to notice:* type checking is a separate step before the program runs; at runtime only
libraries that choose to read the hints do anything with them.

`@runtime_checkable` lets `isinstance(x, Notifier)` work at runtime, but it only checks that an
attribute called `send` exists. A class with `def send(self): return "no"` passes
`isinstance(..., Notifier)`. mypy is the tool that checks the signature.

### Enums

`IntEnum` members compare as integers (`Priority.HIGH > Priority.MEDIUM`), which is what makes the
sort above work. `StrEnum` members *are* strings, so they serialize to JSON without conversion.
Both catch typos: `Priority["URGNT"]` raises `KeyError`, where a bare string would flow through
silently.

### Type hints you will read every day

| Hint | Meaning |
|---|---|
| `list[str]`, `dict[str, int]`, `tuple[int, ...]` | built-in generics |
| `str \| None` | optional value |
| `Literal["low", "high"]` | only these exact values |
| `Callable[[str], bool]` | a function from str to bool |
| `def first[T](items: list[T]) -> T` | a generic function (3.12 syntax) |

This repo runs `mypy --strict` on `common/` in CI. Without `--strict` (or `check_untyped_defs`),
mypy skips the bodies of functions that have no annotations at all, which is how unchecked code
slips through.

### Why it is designed this way

- **Structural over nominal for interfaces.** Python code has always relied on duck typing:
  files, sockets, and in-memory buffers are interchangeable because they share `read()`, not a base
  class. Protocols (PEP 544) write down that existing practice so a checker can verify it. The
  nominal alternative, abstract base classes, makes every implementation import and inherit from
  your base class. That couples the implementation to your package, and it is impossible for
  classes you don't own. With a Protocol, `FakeLLM` in `common/llm/fake.py` satisfies
  `LLMProvider` without importing it. The cost is **accidental conformance**: an unrelated class
  with a `send` method of the same signature also fits. Specific method names and full signatures
  make that rare.
- **Generated code over a base class.** Dataclasses generate real methods once, at class creation.
  The alternative, a base class that loops over fields with reflection on every `==`, would be
  slower and would force an inheritance relationship. A dataclass stays a plain class.
- **Hints not enforced at runtime.** Checking every argument on every call would slow every
  function, and it would break the large body of existing unannotated code. Keeping hints as
  metadata allows gradual adoption and lets you choose where to pay for runtime validation:
  at trust boundaries, with Pydantic.
- **`eq=True` removes `__hash__`.** A dict finds a key by its hash. If a mutable object's fields
  changed after it was stored as a key, its hash would change and the entry would become
  unreachable. Python prevents that by making mutable dataclasses unhashable unless you freeze them.

### Variants and related ideas

- **`abc.ABC` with `@abstractmethod`**: the nominal alternative. Use it when you want shared
  implementation code in the base class, or want instantiation to fail if a method is missing.
- **`typing.NamedTuple`**: an immutable record that is also a tuple (indexable, unpackable).
- **`TypedDict`**: describes the keys and value types of a plain dict. You will meet it for JSON
  messages that must stay dicts.
- **Pydantic `BaseModel` (01.05)**: looks like a dataclass but validates and converts input at
  runtime.
- **`kw_only=True`** on a dataclass makes every field keyword-only, which avoids argument-order
  mistakes in classes with many fields.
- **pyright**: another static type checker with the same hint syntax and slightly different rules.
- **Later in the course:** the provider interfaces in `common/llm/base.py` are Protocols. Module 04
  swaps providers through them, and tests inject `FakeLLM`.

### Failure modes and limits

- **Equality that ignores fields.** As the worked example showed, `compare=False` fields don't
  count. Two different tickets with the same priority and timestamp are `==`. Choose `compare`
  flags for what "the same" should mean, not only for sorting.
- **Frozen is shallow.** A frozen dataclass with a `list` field blocks `obj.tags = [...]` but not
  `obj.tags.append("x")`. Hashing it then fails with `TypeError: unhashable type: 'list'`. Use a
  `tuple` for collections inside frozen classes.
- **Field order errors.** A field without a default after one with a default raises
  `TypeError: non-default argument 'b' follows default argument` when the class is created.
- **Ordering with missing values.** `order=True` compares whatever is in the fields. A `None` in
  `created_at` raises `TypeError: '<' not supported between instances of 'datetime.datetime' and 'NoneType'`
  in the middle of a sort.
- **`Any` and untyped code.** A value typed `Any` turns off checking wherever it flows. The result
  of `json.loads` is `Any`, which is one more reason to validate parsed JSON with Pydantic.
- **Runtime Protocol checks are shallow.** `isinstance` with `@runtime_checkable` confirms names,
  not signatures or behaviour.
- **When not to use these tools:** a short throwaway script needs none of them; a class with real
  behaviour and invariants (a connection pool) is better written by hand than as a dataclass; and
  data from outside your process needs runtime validation (01.05), not only hints.

### Check your understanding

1. You add `@dataclass(order=True)` to a class whose fields are `name: str` then `score: int`.
   What does `sorted()` sort by?

   <details><summary>Answer</summary>

   By `name` alphabetically, and by `score` only when two names are equal. Ordering compares the
   tuple of compared fields in declaration order. To sort by score, declare `score` first or mark
   `name` with `compare=False`.

   </details>

2. Why can't a plain `@dataclass` instance be used as a dict key, while a `frozen=True` one can?

   <details><summary>Answer</summary>

   A plain dataclass generates `__eq__`, which sets `__hash__` to `None`: a mutable object whose
   fields changed would change its hash and get lost in the dict. `frozen=True` blocks assignment,
   so Python generates `__hash__` from the compared fields.

   </details>

3. A class `AuditLog` has `def send(self, recipient: str, message: str) -> bool` but writes to a
   log file. Does it satisfy `Notifier`? Is that a problem?

   <details><summary>Answer</summary>

   Yes, it satisfies it structurally, because the name and signature match. That is accidental
   conformance, and mypy will not object if you pass it to `escalate`. Specific method names and
   behaviour-checking tests keep the risk low.

   </details>

4. `def double(x: int) -> int: return x * 2` is called as `double("ab")`. What happens at runtime,
   and what does mypy say?

   <details><summary>Answer</summary>

   At runtime it returns `"abab"`: hints are not enforced and `str * int` is valid. mypy reports an
   `arg-type` error at the call site because `"ab"` is a `str`, not an `int`.

   </details>

5. In step 5, why is `isinstance("text", Notifier)` `False` but `isinstance(pager, Notifier)`
   `True`, and what does `isinstance` *not* check?

   <details><summary>Answer</summary>

   `@runtime_checkable` makes `isinstance` check that the object has an attribute named `send`.
   `PagerNotifier` has one; `str` does not. It does not check the parameters or the return type,
   so a `send(self)` with no arguments would also pass.

   </details>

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
- **Forgetting that `compare=False` also changes `==`.** Two `Ticket`s with different IDs but the same priority and timestamp are equal. If you deduplicate with `==`, you lose tickets.
- **Assuming `frozen=True` freezes nested data.** A list field inside a frozen dataclass can still be appended to, and the instance is then unhashable. Use tuples.
- **Floats for money.** `0.1 + 0.2 != 0.3`. Use `Decimal`, or integer cents.
- **Overusing inheritance.** Composition plus Protocols is usually simpler and easier to test.
- **Silencing mypy with `Any` or `# type: ignore`.** Each one hides a whole class of errors. Leave a short comment explaining why, as `main.py` does for the deliberate frozen assignment.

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
