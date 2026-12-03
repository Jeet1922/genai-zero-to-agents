# 01.01 — Python's Mental Model
> Prerequisites: [00.03](../../00-orientation/03-verifying-setup/README.md) | Time: 45 min | Requires: local
> Library versions: Python 3.12 standard library only

## Learning Objectives

You will be able to:

1. Explain Python variables as names bound to objects, and predict when two names share one object.
2. Tell mutation from rebinding, and spot the mutable-default-argument bug.
3. Use `==` and `is` correctly, and explain why Python is dynamically but strongly typed.
4. Predict the truthiness of common values and write EAFP-style error handling.
5. Inspect any object in the REPL with `type`, `dir`, and `help`.

## Connecting to What You Know

If you have worked with references to heap objects, you already know most of Python's model.
**Every** Python value is an object on the heap, and every variable is a reference to one.
There are no value types and no copy-on-assignment: `b = a` copies the reference, never the
object. Function arguments work the same way, so a function that mutates a list you pass in
changes your list. This is the single most common source of surprises for experienced
developers who are new to Python.

Indentation is syntax. A block is whatever is indented under a line ending in `:`. The
formatter used in this course, `ruff format`, keeps it consistent, so you never argue about it.

## The Big Idea (Plain English)

Think of a warehouse full of objects on shelves, and a pad of sticky notes. Writing
`ticket = {...}` does two things: it puts a new object (a dict) on a shelf, and it sticks a note
labeled "ticket" on that object. The note is not the object, and it does not contain the
object. It only says "this one".

Now write `alias = ticket`. Python does not copy anything onto a new shelf. It peels off a second
note, writes "alias" on it, and sticks it on **the same object**. If you write on the object
through one note (`alias["category"] = "billing"`), anyone looking through the other note sees
the change, because there is only one object to look at. Moving a note is a different action:
`ticket = {}` takes the "ticket" note off the old object and sticks it on a new empty dict. The
old object and its "alias" note are untouched. Calling a function works the same way: the
function's parameters are fresh notes stuck on the objects you passed in, so a function that
writes on a list you gave it changes your list.

Some objects on the shelves are sealed in glass (strings, numbers, tuples). You can stick notes
on them, but nobody can write on them. Any "change" to a sealed object really means building a
new object and moving the note to it.

The analogy breaks down in two places. Real sticky notes can sit loose on a desk, but a Python
name always points at some object; even "nothing" is an object, `None`. And a warehouse keeps
objects forever, while Python throws an object away as soon as no note (or other object) points
at it any more.

## Where You've Seen This

In GenAI code, conversation history is usually a list of message dicts that gets passed around.
A common production bug: a helper appends a system message to the list it was given, and that
system message ends up in every later request, because every caller shared one list. The same
thing happens with a `tags=[]` default argument that silently collects tags from every ticket.
Both bugs appear in this lesson.

## How It Actually Works

### The problem: one list, many owners

Here is a bug that reaches production in GenAI code regularly. A helper adds a system message to
a conversation before sending it to a model:

```python
def with_system_prompt(history):
    history.insert(0, {"role": "system", "content": "Be concise."})
    return history


history = [{"role": "user", "content": "Where is my order?"}]
request_1 = with_system_prompt(history)
request_2 = with_system_prompt(history)
print(len(history))  # 3, not 1
```

The author expected `history` to stay at one message. It now holds two system messages and the
user message, and every later request grows by one more. Nothing raised an error. The cause is
not the helper's logic but Python's model of what a variable is. Once you hold that model in
your head, this bug is obvious on sight; without it, it looks random.

### Intuition, built step by step

**Step 1: everything is an object.** Every value Python works with (an `int`, a `str`, a `dict`,
a function, a class, a module) is an **object**: a block of memory managed by the interpreter.
There is no separate category of plain values that get copied around.

**Step 2: every object has three properties.** Its **identity** never changes while the object
exists; `id(obj)` returns it as an integer (in CPython, the standard interpreter you installed,
it is the memory address). Its **type** decides what operations it supports; `type(obj)`
returns it. Its **value** is the data it holds, which may or may not be allowed to change.

**Step 3: a variable is a name in a namespace.** A **namespace** is a mapping from names to
objects. Module-level names live in a dict you can inspect with `globals()`; each function call
gets its own namespace for its local names. A name holds a **reference** to an object, never
the object itself.

**Step 4: assignment binds a name.** `x = expr` evaluates `expr` to an object, then makes the
name `x` refer to it. This is called **binding**. If `x` already referred to something,
that old reference is simply replaced. Assignment never copies an object.

**Step 5: calls bind too.** Calling `f(history)` binds the parameter name inside `f` to the same
object the caller's `history` refers to. This is sometimes called **pass by object reference**
(or "call by sharing"): the function gets a new name, not a new object. If the function mutates
the object, the caller sees it. If the function rebinds its parameter name, the caller does not.

**Step 6: some objects can change and some cannot.** A **mutable** object's value can change in
place (`list`, `dict`, `set`, most user classes). An **immutable** object's value is fixed at
creation (`int`, `float`, `bool`, `str`, `bytes`, `tuple`, `frozenset`, `None`). "Changing" an
immutable object really means creating a new object and rebinding the name.

With those six steps, the bug above is explained: `history`, the `history` parameter inside the
helper, `request_1`, and `request_2` are four names for one list, and `insert` mutates it.

### Names, objects, identity

```mermaid
flowchart LR
    ticket((ticket)) --> D["dict object<br/>id 0x7f..a0<br/>{'id': 'T-10001', ...}"]
    alias((alias)) --> D
    shallow((shallow)) --> D2["new dict object<br/>id 0x7f..c8"]
    D --> L["list object<br/>['refund', 'vip']"]
    D2 --> L
```

*What to notice:* `alias` points at the same dict. A shallow copy is a new dict whose values
still point at the same inner list. `copy.deepcopy` copies the inner objects too.

- `id(obj)` is the object's identity (in CPython, its memory address). `a is b` compares
  identities. `a == b` calls `a.__eq__(b)` and compares values.
- Use `is` only for singletons: `None`, `True`, `False`. Small integers and short strings are
  sometimes cached by the interpreter, so `x is 5` may work by accident and then fail.

A **singleton** is a value of which exactly one object ever exists. There is one `None` object
in a running interpreter, so `x is None` is both correct and the fastest possible check.

### Precise definitions

| Term | Definition | How to observe it |
|---|---|---|
| object | a value managed by the interpreter, with identity, type, and value | anything |
| identity | an integer unique among objects alive at the same time | `id(x)` |
| binding | an entry in a namespace from a name to an object | `globals()`, `locals()` |
| `a is b` | True if both names refer to the same object, `id(a) == id(b)` | |
| `a == b` | calls `a.__eq__(b)`; for built-ins, compares contents | |
| mutation | an operation that changes an object's value in place | `append`, `d[k] = v`, `+=` on a list |
| rebinding | an assignment that points a name at a different object | `x = ...`, `+=` on a str |
| shallow copy | a new outer container whose items are the same objects as the original's | `copy.copy`, `dict(d)`, `{**d}`, `lst[:]` |
| deep copy | a new container with recursively copied contents | `copy.deepcopy` |

**Garbage collection.** CPython tracks, for every object, how many references point at it. This
is **reference counting**. When the count drops to zero (the last name was rebound or went out of
scope, and no container holds it), the object is freed immediately. Objects that point at each
other in a cycle never reach zero on their own, so a second mechanism, the **cyclic garbage
collector**, runs periodically to find and free unreachable cycles. You rarely think about
either, but they explain why rebinding a name can free memory, and why "the object went away"
is never something you do explicitly.

### Worked example by hand: tracing `main.py`

Label each object as it is created (O1, O2, ...) instead of using real addresses, which change
on every run. "Names" lists the names and container slots that refer to the object.

**Steps 1 and 2** of `main.py`:

| Line | Objects after the line | Names and references |
|---|---|---|
| `ticket = {"id": ..., "category": "returns", "tags": ["refund"]}` | O1 dict, O2 list `['refund']` | `ticket` → O1; `O1["tags"]` → O2 |
| `alias = ticket` | no new object | `alias` → O1 |
| `alias["category"] = "billing"` | O1 mutated | `ticket["category"]` now reads `billing` |
| `shallow = copy.copy(ticket)` | O3 new dict | `shallow` → O3; `O3["tags"]` → **O2** |
| `deep = copy.deepcopy(ticket)` | O4 dict, O5 list `['refund']` | `deep` → O4; `O4["tags"]` → O5 |
| `ticket["tags"].append("vip")` | O2 mutated to `['refund', 'vip']` | seen through O1 and O3; O5 unchanged |

That is exactly the "Run It" output: `category after alias edit billing`, `alias is ticket True`,
original and shallow tags `['refund', 'vip']`, and deep copy tags `['refund']`.

**Step 4**, mutation versus rebinding:

| Line | Objects | Names |
|---|---|---|
| `priorities = ["low", "medium"]` | O6 | `priorities` → O6 |
| `same = priorities` | | `same` → O6 |
| `priorities.append("high")` | O6 is now `['low', 'medium', 'high']` | both names see 3 items |
| `priorities = [*priorities, "urgent"]` | O7 `['low', 'medium', 'high', 'urgent']` | `priorities` → O7; `same` → O6 |

**Augmented assignment** (`+=`) is a trap because it means different things by type. For a list,
`lst += ["x"]` calls `list.__iadd__`, which mutates O6 in place and rebinds `lst` to the same
object. For a string, there is no in-place version, so `s += "x"` builds a new string:

| Line | `id` before == `id` after? | Why |
|---|---|---|
| `s = "ab"; s += "x"` | False | `str` is immutable, a new object `"abx"` is bound to `s` |
| `lst = [1]; lst += [2]` | True | `list.__iadd__` extends the same object |

**Step 5**, the mutable default argument. A `def` statement is executed at runtime, like any
other statement. When Python executes it, it evaluates each default expression once and stores
the resulting objects in the function's `__defaults__` tuple.

| Moment | What happens | State of O8 |
|---|---|---|
| `def tag_ticket(..., tags=[])` runs | O8 `[]` is created and stored in `tag_ticket.__defaults__` | `[]` |
| `tag_ticket(t1, "refund")` | `tags` → O8; append; `t1["tags"]` → O8 | `['refund']` |
| `tag_ticket(t2, "damaged")` | `tags` → O8 again; append; `t2["tags"]` → O8 | `['refund', 'damaged']` |

So `t2["tags"]` is `['refund', 'damaged']`, and `__defaults__` prints as
`(['refund', 'damaged'],)`, matching the output. `t1["tags"]` is the same O8, so ticket T-1
silently gained the `damaged` tag too. The fixed version evaluates `[]` inside the body, on every
call, so each call creates its own list:

```python
def tag_ticket_fixed(ticket, tag, tags=None):
    tags = [] if tags is None else tags
```

### Mutable vs. immutable

| Immutable (cannot change after creation) | Mutable |
|---|---|
| `int`, `float`, `bool`, `str`, `bytes`, `tuple`, `frozenset`, `None` | `list`, `dict`, `set`, most user classes |

`s += "x"` on a string builds a **new** string and rebinds `s`. `lst += ["x"]` on a list mutates
the list in place. The two lines look the same and behave differently.

Immutability is shallow. A tuple cannot change which objects it holds, but if it holds a list,
that list can still change. A strange consequence: with `t = ([],)`, the line `t[0] += [1]`
first extends the list (it is mutable) and then raises `TypeError` when it tries to store the
result back into the tuple. After the error, `t` is `([1],)`.

### Dynamic but strong typing

*Dynamic:* a name can be rebound to an object of any type, and types are checked when code
runs. *Strong:* Python doesn't silently convert between unrelated types, so `"42" + 1` raises
`TypeError` instead of guessing. Type hints (01.04) add optional static checking without
changing runtime behavior.

In terms of the model above, the type belongs to the **object**, not to the name. In Step 6 of
`main.py`, the name `value` first refers to a `str` object and then to an `int` object. The
`+` operator asks the left object's type (`str.__add__`) what to do with an `int`, and `str`
refuses, producing the message shown in the output:
`can only concatenate str (not "int") to str`. You convert explicitly instead: `int("42") + 1`
is `43`.

### Truthiness

In `if x:`, Python calls `bool(x)`. These are falsy: `None`, `False`, `0`, `0.0`, `""`, and
empty containers (`[]`, `{}`, `set()`, `()`). Everything else is truthy unless its class
defines `__bool__` or `__len__` to say otherwise. `if items:` is the idiomatic emptiness check,
but beware when `0` or `""` is a valid value. Write `if value is not None:` in that case.

The precise rule: `bool(x)` calls `type(x).__bool__(x)` if it exists. If not, it calls
`__len__` and treats a length of 0 as false. If neither exists, the object is truthy. So
`[0]` is truthy (length 1, even though its only item is falsy), and `0.0` is falsy.

### Everything is an object

Functions, classes, and modules are objects with attributes. You can store them in dicts, pass
them as arguments, and inspect them. `type(dict)` is `type`, which means classes are objects
too. Module 07 uses this when it turns ordinary functions into tools an LLM can call.

Step 8 of `main.py` stores `first_response_hours` and `str.upper` as dict values and calls one
through the dict. A function object carries its name (`__name__`), its docstring (`__doc__`),
its parameter annotations (`__annotations__`), and its defaults (`__defaults__`). A
tool-calling framework reads exactly these attributes to describe your function to a model.

### EAFP over LBYL

Python style prefers "easier to ask forgiveness than permission" (try the operation, catch
the specific exception) over "look before you leap" (check every condition first). EAFP avoids
race conditions between the check and the use, and keeps the main path readable. Catch the
narrowest exception you expect. A bare `except:` also swallows `KeyboardInterrupt` and real bugs.

Traced on Step 9: for `{"first_response_minutes": "90"}`, `int("90")` is 90 and 90 / 60 is
1.5. For `"n/a"`, `int` raises `ValueError`, caught by the second `except`, so the result is
`None`. For `{}`, the lookup raises `KeyError` before `int` runs, caught by the first `except`.
An LBYL version would need `"first_response_minutes" in ticket` plus a digit check, and the digit
check would still miss inputs like `" 90"` that `int` accepts.

### Why Python is designed this way

- **One reference model instead of value and reference types.** A model where small values are
  copied on assignment and large ones are shared forces you to know which kind every type is.
  Python makes every assignment the same cheap operation (copy one reference), and puts the
  safety question into mutability instead: immutable objects can be shared freely, because
  nobody can change them.
- **Defaults evaluated once.** Re-evaluating a default on every call would require storing the
  default expression as code and running it each time, and its result could depend on variables
  that changed since the `def`. Evaluating once is simpler and faster. The cost is the
  mutable-default trap, which linters catch (ruff rule B006).
- **Strong typing.** Silent conversions such as treating `"42" + 1` as `43` or `"421"` hide bugs
  until data reaches an unexpected state. Raising `TypeError` at the line that mixes types puts
  the error where the bug is.

### Variants you will meet later

- **Frozen dataclasses and Pydantic models** (01.04, 01.05) let you make your own immutable
  records, so they can be shared between functions without defensive copies.
- **Message lists in LLM code** (Module 04) are exactly the mutable shared lists from the
  problem above. Library functions in this course return new lists instead of mutating inputs.
- **`copy.deepcopy`** is safe but costs time proportional to the size of the whole structure.
  For a large conversation history, building a new outer list (`[*history, new_message]`) is
  usually enough, because the messages themselves are never mutated.

### Failure modes and how to recognise them

- **Something changed and you didn't change it.** Look for a second name for the same object: a
  function argument, a shallow copy, or a default value. `a is b` confirms it.
- **State leaks between calls of the same function.** Almost always a mutable default. Print
  `func.__defaults__`.
- **A check passes in testing and fails in production.** `is` used for values: small integers
  from -5 to 256 are cached, so `a is b` may be True for 256 and False for 257.
- **An error swallowed silently.** A bare `except:` or `except Exception:` hid a real bug.

### The REPL

Run `uv run python` to get an interactive prompt. Three built-ins answer most questions:
`type(x)`, `dir(x)` (attribute names), and `help(x)` (docs). Exit with `exit()` or Ctrl-D.

### Check your understanding

1. After `a = [1, 2]; b = a; a = a + [3]`, what is `b`?

   <details><summary>Answer</summary>

   `[1, 2]`. `a + [3]` builds a new list and rebinds `a`; `b` still refers to the original.
   With `a += [3]` instead, `b` would be `[1, 2, 3]`, because `+=` mutates a list in place.

   </details>

2. A function `def f(items): items = sorted(items)` is called as `f(my_list)`. Is `my_list` sorted afterwards?

   <details><summary>Answer</summary>

   No. `sorted` returns a new list, and the assignment rebinds only the function's local name.
   `items.sort()` would mutate the caller's list.

   </details>

3. Why does `tag_ticket(t1, "refund")` followed by `tag_ticket(t2, "damaged")` change `t1["tags"]`?

   <details><summary>Answer</summary>

   Both calls bind `tags` to the single default list created when `def` ran, and both tickets
   store a reference to that one list. Appending `"damaged"` for T-2 mutates the list T-1 refers to.

   </details>

4. Is `bool([0])` True or False, and why?

   <details><summary>Answer</summary>

   True. A list has no `__bool__`, so Python uses `__len__`, which is 1. The value of the item
   inside does not matter.

   </details>

5. Which of `copy.copy(d)`, `dict(d)`, `{**d}`, and `copy.deepcopy(d)` protect you from a nested list being changed through `d`?

   <details><summary>Answer</summary>

   Only `copy.deepcopy(d)`. The other three are shallow copies: a new outer dict whose values are
   the same objects as in `d`.

   </details>

## Code Walkthrough

`main.py` runs nine short demonstrations on support-ticket dicts.

- **Steps 1–2** create a ticket, an alias, a shallow copy, and a deep copy, then mutate the
  original's `tags` list. Only the deep copy is unaffected.
- **Step 4** contrasts `priorities.append(...)`, a mutation every name sees, with
  `priorities = [*priorities, "urgent"]`, which builds a new list. `[*a, x]` unpacks `a` into a
  new list literal.
- **Step 5** calls the buggy `tag_ticket` twice and prints `tag_ticket.__defaults__` to show
  the shared list. `# noqa: B006` tells ruff the bug is intentional.
- **Step 9** calls `first_response_hours` on three records. `int(...)` raises `ValueError` for
  `"n/a"`, and a missing key raises `KeyError`. Each is caught specifically.

## Run It

```bash
uv run python modules/01-python-for-developers/01-pythons-mental-model/main.py
```

Output (captured in CI; trimmed):

```text
[Step 1] Names are labels on objects, not boxes that hold values
------------------------------------------------------------------------
  category after alias edit    billing
  alias is ticket              True
  id(ticket) == id(alias)      True

[Step 2] Shallow vs. deep copies
------------------------------------------------------------------------
  original tags                ['refund', 'vip']
  shallow copy tags            ['refund', 'vip']
  deep copy tags               ['refund']
...
[Step 5] The mutable default argument trap
------------------------------------------------------------------------
  buggy: T-2 tags              ['refund', 'damaged']
  fixed: T-4 tags              ['damaged']
  buggy default now holds      (['refund', 'damaged'],)

[Step 6] Dynamic typing, but strong typing
------------------------------------------------------------------------
  type('42')                   str
  type(42)                     int
  '42' + 1 raises TypeError    can only concatenate str (not "int") to str
  int('42') + 1                43
...
[Step 9] EAFP: ask forgiveness, not permission
------------------------------------------------------------------------
  minutes='90'                 1.5
  minutes='n/a'                None
  minutes='<missing>'          None
```

## Experiment

1. In step 2, replace `copy.copy(ticket)` with `dict(ticket)` and then with `{**ticket}`. Are these shallow or deep?
2. Open the REPL and run `a = 256; b = 256; a is b`, then the same with `257`. Explain why the result tells you nothing about your program's correctness.
3. Change `tag_ticket_fixed` to use `tags = tags or []`. Find an input where it behaves differently from the `is None` version. (Hint: pass an empty list you own.)
4. Run `help(dict.get)` and `dir(first_response_hours)` in the REPL. Which attributes would a tool-calling framework read to describe a function to an LLM?

## Exercises

Open `exercises.py`.

1. **Easy:** `describe(value)` returns the type name and truthiness.
2. **Medium:** `add_note(note, notes=None)` uses the sentinel pattern correctly and respects a list the caller passes in.
3. **Hard:** `merge_tickets(base, update)` deep-merges two ticket dicts without mutating or sharing objects with either input.

```bash
uv run pytest modules/01-python-for-developers/01-pythons-mental-model --target=exercises
```

## Common Pitfalls

- **Mutable defaults** (`def f(x=[])`, `def f(cfg={})`). ruff rule B006 catches them; this course enables it.
- **Aliasing in nested data.** `copy.copy` and `dict(...)` copy one level only. Nested lists are still shared.
- **`if value:` when 0 is valid.** A first-response time of `0` minutes is falsy. Use `is not None`.
- **Comparing with `is`.** `if status is "open"` may pass in testing and fail in production. Use `==`.
- **Bare `except:`.** It hides bugs and catches Ctrl-C. Catch specific exceptions.

## Industry Reality Check

- **Established:** reference semantics, EAFP, and the idioms in this lesson are stable, and haven't changed in many Python releases.
- **Emerging:** a "free-threaded" CPython build without the global interpreter lock is available as an option (01.07 covers what that means). It doesn't change the object model you learned here.
- **Likely hype:** "Python is slow, so it can't run AI in production." Python orchestrates; the heavy numeric work runs in optimized native libraries (NumPy, PyTorch) or on remote model servers (01.10, Module 04).

## Key Takeaways

- Variables are names bound to objects. Assignment and argument passing copy references, never objects.
- Mutation changes an object for every name bound to it. Rebinding moves one name.
- Default argument values are created once. Use `None` as the default for mutable values.
- Use `==` for values and `is` only for `None`, `True`, and `False`.
- Python is dynamically but strongly typed, and prefers try/except (EAFP) with specific exceptions.

## Go Deeper

- 📄 **Facts and Myths about Python Names and Values**, Ned Batchelder (Beginner). The clearest explanation of names and references, with diagrams. [nedbatchelder.com](https://nedbatchelder.com/text/names.html)
- 🛠 **The Python Tutorial: An Informal Introduction to Python**, Python documentation (Beginner). Quick official tour of the REPL, numbers, strings, and lists. [docs.python.org](https://docs.python.org/3.12/tutorial/introduction.html)
- 🛠 **Data model**, Python Language Reference (Advanced). The official description of objects, identity, mutability, and the special methods behind `==`, `bool()`, and more. [docs.python.org](https://docs.python.org/3.12/reference/datamodel.html)

## Next

[01.02 — Data Structures, Comprehensions, Iterators, and Generators](../02-data-structures-and-generators/README.md)
