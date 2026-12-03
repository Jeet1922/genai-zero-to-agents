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

Think of objects as things on a shelf and variables as sticky notes. `ticket = {...}` puts an
object on the shelf and sticks a note labeled "ticket" on it. `alias = ticket` sticks a second
note on **the same object**. Writing on the object through one note changes what you see
through the other. Moving a note to a different object (`ticket = {}`) leaves the original
object and its other notes alone.

## Where You've Seen This

In GenAI code, conversation history is usually a list of message dicts that gets passed around.
A common production bug: a helper appends a system message to the list it was given, and that
system message ends up in every later request, because every caller shared one list. The same
thing happens with a `tags=[]` default argument that silently collects tags from every ticket.
Both bugs appear in this lesson.

## How It Actually Works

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

### Mutable vs. immutable

| Immutable (cannot change after creation) | Mutable |
|---|---|
| `int`, `float`, `bool`, `str`, `bytes`, `tuple`, `frozenset`, `None` | `list`, `dict`, `set`, most user classes |

`s += "x"` on a string builds a **new** string and rebinds `s`. `lst += ["x"]` on a list mutates
the list in place. The two lines look the same and behave differently.

### Default arguments are evaluated once

`def tag_ticket(..., tags=[])` creates **one** list when the `def` statement runs, and stores
it in `tag_ticket.__defaults__`. Every call that omits `tags` shares it. The fix is the
`None` sentinel:

```python
def tag_ticket_fixed(ticket, tag, tags=None):
    tags = [] if tags is None else tags
```

### Dynamic but strong typing

*Dynamic:* a name can be rebound to an object of any type, and types are checked when code
runs. *Strong:* Python doesn't silently convert between unrelated types, so `"42" + 1` raises
`TypeError` instead of guessing. Type hints (01.04) add optional static checking without
changing runtime behavior.

### Truthiness

In `if x:`, Python calls `bool(x)`. These are falsy: `None`, `False`, `0`, `0.0`, `""`, and
empty containers (`[]`, `{}`, `set()`, `()`). Everything else is truthy unless its class
defines `__bool__` or `__len__` to say otherwise. `if items:` is the idiomatic emptiness check,
but beware when `0` or `""` is a valid value. Write `if value is not None:` in that case.

### Everything is an object

Functions, classes, and modules are objects with attributes. You can store them in dicts, pass
them as arguments, and inspect them. `type(dict)` is `type`, which means classes are objects
too. Module 07 uses this when it turns ordinary functions into tools an LLM can call.

### EAFP over LBYL

Python style prefers "easier to ask forgiveness than permission" (try the operation, catch
the specific exception) over "look before you leap" (check every condition first). EAFP avoids
race conditions between the check and the use, and keeps the main path readable. Catch the
narrowest exception you expect. A bare `except:` also swallows `KeyboardInterrupt` and real bugs.

### The REPL

Run `uv run python` to get an interactive prompt. Three built-ins answer most questions:
`type(x)`, `dir(x)` (attribute names), and `help(x)` (docs). Exit with `exit()` or Ctrl-D.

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
