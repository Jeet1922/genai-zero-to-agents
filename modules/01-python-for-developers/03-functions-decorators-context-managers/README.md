# 01.03 — Functions, Closures, Decorators, and Context Managers
> Prerequisites: [01.02](../02-data-structures-and-generators/README.md) | Time: 1 h | Requires: local
> Library versions: Python 3.12 standard library only (`functools`, `contextlib`)

## Learning Objectives

You will be able to:

1. Use positional-only, keyword-only, `*args`, and `**kwargs` parameters deliberately.
2. Write closures that keep state between calls.
3. Write decorators, including configurable ones such as `@retry(attempts=3)`, that keep the wrapped function's metadata.
4. Write context managers with `@contextmanager` and with `__enter__`/`__exit__`, and explain when exceptions are suppressed.

## Connecting to What You Know

- A **decorator** is middleware for a single function. It's a function that takes a function and returns a wrapped version, which suits cross-cutting concerns like timing, retries, caching, logging, and auth checks. If you have used aspect-oriented interceptors or HTTP middleware, it's the same idea at function scope.
- A **context manager** is guaranteed setup and teardown around a block, like try-with-resources or a scoped resource. It is how Python closes files, releases locks, commits transactions, and restores settings.
- A **closure** is a function that carries variables from the scope where it was created. It's a lightweight object with one method.

## The Big Idea (Plain English)

A decorator is gift wrapping. The present inside doesn't change. The wrapping adds things around
it: a card with the time it was sent, a "fragile" sticker, a note saying "if nobody answers,
try again tomorrow". Anyone who receives the package handles the wrapping first, and the wrapping
decides when to open the box. You can wrap a wrapped present again, and the outer layer is the
one people touch first. A decorator works the same way: `@timed` and `@retry` wrap a function,
callers call the wrapper, and the wrapper decides when and how often to call the original.

A context manager is a hotel room. Check-in sets things up: you get a key and the room is
ready. You use the room for as long as you like. Check-out always happens, whether you leave at
the planned time or rush out because of a fire alarm, and the hotel cleans the room and takes
the key back either way. In code, check-in is `__enter__`, your stay is the indented `with`
block, and check-out is `__exit__`, which runs even if the block raises an exception.

A closure is the piece that makes the wrapping possible: a function that remembers the
variables from the place where it was made, like a wrapping that remembers whose present it is.

The analogies break down in two places. Gift wrapping is passive, but a decorator's wrapper is
code that can change the result, call the original several times, or never call it at all.
And a hotel always takes the key back silently, while a context manager can choose what to do
with the "fire alarm": let the exception continue, or swallow it.

## Where You've Seen This

Every LLM API call in production goes through some form of `@retry` with exponential backoff,
because model providers return rate-limit (429) and overload (5xx) errors under load. Tracing
libraries (Module 12) decorate functions to record spans. Web frameworks register routes with
decorators (`@app.get("/tickets")` in 01.09). Database sessions and temporary configuration use
context managers.

## How It Actually Works

### The problem: cross-cutting code everywhere

Every call to a model provider needs the same extra code: measure how long it took, retry
transient failures with growing waits, and make sure resources are released. Written inline,
each call site looks like this:

```python
for attempt in range(1, 6):
    start = time.perf_counter()
    try:
        rate = api.rate("international")
        break
    except ConnectionError:
        if attempt == 5:
            raise
        time.sleep(0.02 * 2 ** (attempt - 1))
    finally:
        print(f"took {(time.perf_counter() - start) * 1000:.1f} ms")
```

Ten lines of plumbing for one line of work, copied to every call site, with slightly different
bugs in each copy. Three Python features fix this: closures let a function carry configuration,
decorators wrap behavior around a function once, and context managers guarantee cleanup around
a block. Together they let you write `@retry(attempts=5)` once and keep the call site to one line.

### Intuition, built step by step

**Step 1: functions are objects.** From 01.01, a function is an object like any other. You can
pass it as an argument, return it from another function, and store it in a variable.

**Step 2: functions can be defined inside functions.** A `def` inside another function runs
every time the outer function runs, and creates a new function object each time.

**Step 3: an inner function can use the outer function's variables, even after the outer
function has returned.** That is a closure. The outer function can return the inner one, and
the inner one still works.

**Step 4: a function can take a function and return a new function.** If the new function calls
the original with some extra behavior around it, you have a decorator.

**Step 5: `@` is shorthand for Step 4.** `@timed` above a `def` means "after defining this
function, pass it to `timed` and bind the name to whatever comes back".

**Step 6: if you need settings, add one more layer.** `retry(attempts=5)` is a function that
returns a decorator. It is a closure over `attempts`.

### Parameters

```python
def shipping_quote(weight_kg, /, zone, *, express=False): ...
```

- Parameters before `/` are positional-only, so callers can't depend on their names.
- Parameters after `*` are keyword-only, so callers must write `express=True`, which makes call sites readable.
- `*args` gathers extra positional arguments into a tuple. `**kwargs` gathers extra keyword arguments into a dict. In a call, `f(*items, **options)` unpacks them.

Python binds arguments to parameters in a fixed order: positional arguments fill positional
parameters left to right, then keyword arguments fill parameters by name, then defaults fill
whatever is left. Anything that doesn't fit goes into `*args` or `**kwargs` if they exist, and
raises `TypeError` if they don't.

Worked example, using the formula in `main.py`, price = (base + 1.75 × weight) × (1.8 if express else 1.0),
rounded to 2 decimals:

| Call | Binding | Calculation | Result |
|---|---|---|---|
| `shipping_quote(2.5, "domestic")` | weight_kg=2.5, zone="domestic", express=False | 6.0 + 1.75 × 2.5 = 10.375 | 10.38 |
| `shipping_quote(2.5, zone="domestic", express=True)` | same, express=True | 10.375 × 1.8 = 18.675 | 18.68 |
| `shipping_quote(2.5, "domestic", True)` | three positional values, but only two positional parameters | | `TypeError` |

These match the output, including the error text `takes 2 positional arguments but 3 were given`.
For `log_event("refund", "T-10042", amount=59.95, by="agent-7")`, `event` is `"refund"`,
`args` is the tuple `("T-10042",)`, and `fields` is the dict `{"amount": 59.95, "by": "agent-7"}`.

### Closures and `nonlocal`

An inner function can read variables of the enclosing function even after the enclosing call
has returned; Python keeps them in "cells" (`fn.__closure__`). To **rebind** such a variable,
declare it `nonlocal`. Mutating it (for example `items.append(...)`) doesn't need `nonlocal`.

Precisely: when Python looks up a name, it searches four scopes in order, known as **LEGB**:
**L**ocal (the current function), **E**nclosing (outer functions, innermost first), **G**lobal
(the module), and **B**uilt-in (names like `len`). A variable that an inner function uses from
an enclosing scope is a **free variable** of the inner function. Python stores each free
variable in a **cell**, a tiny box that both functions share, so the variable outlives the outer
call. An assignment inside a function normally creates a local variable. `nonlocal calls` says
"assignments to `calls` in this function go to the enclosing cell instead".

Worked example: `allow = make_rate_limiter(max_calls=2)`, then three calls.

| Moment | Cell `calls` | Cell `max_calls` | `calls <= max_calls` | Returns |
|---|---|---|---|---|
| after `make_rate_limiter(2)` returns | 0 | 2 | | |
| 1st `allow()` | 1 | 2 | 1 ≤ 2 | True |
| 2nd `allow()` | 2 | 2 | 2 ≤ 2 | True |
| 3rd `allow()` | 3 | 2 | 3 ≤ 2 is false | False |

The output shows `[True, True, False]` and the captured variables `{'calls': 3, 'max_calls': 2}`,
read from `allow.__code__.co_freevars` (the names) and `allow.__closure__` (the cells). A second
call to `make_rate_limiter` creates new cells, so two limiters never share a count. A closure is
effectively an object with one method and private fields.

**Late binding.** A closure stores the variable, not its value at creation time. In
`[lambda: i for i in range(3)]`, all three lambdas share one variable `i`, which is 2 when the
loop ends, so each returns 2. A default argument (`lambda i=i: i`) is evaluated at definition
time, which captures the value instead.

### Decorators

```python
@timed
def get_rate(zone): ...
# is exactly:
def get_rate(zone): ...


get_rate = timed(get_rate)
```

A decorator with arguments is a **decorator factory**: `@retry(attempts=5)` first calls
`retry(attempts=5)`, which returns the real decorator.

```mermaid
flowchart LR
    A["retry(attempts=5)"] -->|returns| B[decorator]
    B -->|"decorator(get_rate)"| C[wrapper]
    C -->|calls, catches, sleeps, retries| D[original get_rate]
```

*What to notice:* three layers, each a closure over the one outside it. `wrapper` can see
`attempts` and `func` because of closures.

Always apply `functools.wraps(func)` to the wrapper. It copies `__name__`, `__doc__`, and
`__wrapped__`; without it every decorated function would report itself as `wrapper`. That
matters to debuggers, loggers, and frameworks that turn function docstrings into LLM tool
descriptions (Module 07).

`functools.wraps` also copies `__module__`, `__qualname__`, and `__annotations__`, and sets
`__wrapped__` to the original function, so tools can unwrap a decorated function to inspect the
real signature.

The type hints `def timed[**P, R](func: Callable[P, R]) -> Callable[P, R]` use Python 3.12's
generic syntax. `P` (a ParamSpec) captures the wrapped function's parameters, so type checkers
still check calls to the decorated function. 01.04 covers type hints.

### Worked example: applying and calling two stacked decorators

`main.py` defines:

```python
@timed
@retry(attempts=5, base_delay=0.02)
def get_rate(zone: str) -> float: ...
```

**At definition time**, Python evaluates the decorator expressions top to bottom and applies them
bottom to top, so the code is equivalent to:

1. `d = retry(attempts=5, base_delay=0.02)`: returns `decorator`, a closure over `attempts=5`,
   `base_delay=0.02`, `on=(ConnectionError, TimeoutError)`, and `sleep=time.sleep`.
2. `r = d(get_rate)`: returns the retry `wrapper`, a closure over the original `get_rate`.
3. `t = timed(r)`: returns the timing `wrapper`, a closure over `r`.
4. `get_rate = t`. Thanks to `functools.wraps`, `t.__name__` is still `get_rate`.

**At call time**, `get_rate("international")` runs the layers from the outside in:

| Time | Layer | Event |
|---|---|---|
| start | timed | records `start` |
| attempt 1 | retry | calls the original; `api.rate` sleeps 10 ms, raises `ConnectionError`; retry sleeps 0.02 × 2⁰ = 0.02 s |
| attempt 2 | retry | 10 ms, raises again; sleeps 0.02 × 2¹ = 0.04 s |
| attempt 3 | retry | 10 ms, returns `19.0` |
| end | timed | `finally` prints the elapsed time, then `19.0` is returned |

Expected elapsed time: 3 calls × 10 ms + 20 ms + 40 ms = 90 ms. The run printed
`get_rate took 90.4 ms`; the extra fraction of a millisecond is interpreter overhead and sleep
precision. `upstream calls made 3` confirms three attempts, and there is one `[timed]` line,
because `timed` wraps the whole retry loop. Swap the order and `timed` would wrap each attempt
separately (Experiment 1).

### Exponential backoff

After failure *n*, wait `base_delay × 2^(n-1)`: 0.02 s, 0.04 s, 0.08 s, and so on. Doubling
backs off fast enough to relieve an overloaded service and gives up after a bounded number of
attempts. Production code also adds random **jitter**, so that many clients that fail at the
same moment don't all retry at the same moment. Module 04.06 adds it. Retry only errors that
can succeed on a second try (connection resets, timeouts, 429, 503), never validation errors.

Precisely, with `attempts` = A and `base_delay` = b (seconds):

- delay after failure n, for n = 1 to A − 1: dₙ = b × 2ⁿ⁻¹
- there is no wait after failure A; the wrapper re-raises the last exception
- worst-case total waiting time: b × (2⁰ + 2¹ + ... + 2^(A−2)) = b × (2^(A−1) − 1)

Worked schedule for `@retry(attempts=5, base_delay=0.02)`:

| Failure n | Delay dₙ | Total waited so far |
|---|---|---|
| 1 | 0.02 s | 0.02 s |
| 2 | 0.04 s | 0.06 s |
| 3 | 0.08 s | 0.14 s |
| 4 | 0.16 s | 0.30 s |
| 5 | none, re-raise | 0.30 s |

The formula agrees: 0.02 × (2⁴ − 1) = 0.02 × 15 = 0.30 s. For the always-failing API in
`main.py`, `attempts=3, base_delay=0.01` gives waits of 0.01 s and 0.02 s, then the third
failure is re-raised, which is exactly the `gave up: carrier API reset the connection` line.

**Why doubling, and why jitter.** Retrying immediately turns one failure into a burst of
requests at the moment the service is weakest. A fixed delay helps, but a thousand clients with
a 1-second fixed delay still send a thousand requests every second. Doubling reduces each
client's request rate by half after every failure, so pressure on the service drops quickly.
But if all thousand clients failed at the same moment, they also retry at the same moments
(0.02 s, 0.06 s, 0.14 s later), in synchronized spikes; this is called a **thundering herd**.
Multiplying each delay by a random factor between 0.5 and 1.5 breaks the spikes up: the second
wait, for example, changes from exactly 0.04 s for every client to anywhere between 0.02 s and
0.06 s.

### Context managers

`with X as y:` calls `X.__enter__()` and binds the result to `y`. When the block ends, normally
or by exception, it calls `X.__exit__(exc_type, exc, traceback)`. If `__exit__` returns `True`,
the exception is **suppressed**. Use that sparingly and deliberately. `@contextmanager` turns a
generator into a context manager: code before `yield` is setup, and code in `finally:` is
teardown.

The `with` statement is shorthand for roughly this try/finally structure:

```python
manager = CallBudget(limit=3)
budget = manager.__enter__()
try:
    ...  # the with-block
except BaseException as exc:
    if not manager.__exit__(type(exc), exc, exc.__traceback__):
        raise
else:
    manager.__exit__(None, None, None)
```

With no exception, `__exit__` receives three `None` values. With an exception, it receives the
exception's class, the exception object, and its **traceback** (the record of where it was raised).

Worked example: `CallBudget(limit=3)` with a loop of 5 calls to `spend()`.

| Iteration | `used` after `+= 1` | `used > limit`? | What happens |
|---|---|---|---|
| 1 | 1 | no | continue |
| 2 | 2 | no | continue |
| 3 | 3 | no | continue |
| 4 | 4 | 4 > 3, yes | raises `RuntimeError`; the block stops here |
| 5 | | | never runs |

`__exit__` receives `exc_type=RuntimeError`, prints `used 4/3 calls; error: RuntimeError`, and
returns `exc_type is RuntimeError`, which is `True`. The exception is suppressed and execution
continues after the `with` block, as the output shows. A `KeyError` raised inside the block would
make `__exit__` return `False`, and the `KeyError` would continue up the stack.

**How `@contextmanager` works.** It wraps your generator function in an object whose
`__enter__` calls `next()` on the generator, running your code up to `yield`; the yielded value
is what `as` binds. If the block finishes normally, `__exit__` calls `next()` again, so the code
after `yield` runs. If the block raises, `__exit__` re-raises that exception *inside the
generator, at the `yield` line*. That is why the teardown must sit in `finally:`. Without it, an
exception skips the teardown. Trace for `temporary_env(GENAI_PROVIDER="anthropic")` when the
variable was not set:

1. Setup: `saved` becomes `{"GENAI_PROVIDER": None}`; the variable is set to `anthropic`.
2. `yield`: the block runs and prints `inside with-block anthropic`.
3. `finally`: `old` is `None`, so the variable is removed with `os.environ.pop`.

The output shows `<unset>`, `anthropic`, `<unset>`.

### Why it is designed this way

- **Decorators instead of inheritance.** A base class with a "call with retries" template method
  forces every retried operation into a class hierarchy, and combining retries with timing needs
  yet another class. Decorators compose by stacking, work on plain functions, and keep the
  behavior visible at the definition.
- **Decorators instead of wrapping at each call site.** `retry(...)(api.rate)("domestic")` works
  (`main.py` does it once to show that decorators are ordinary calls), but repeating it at every
  call site brings back the duplication you were trying to remove.
- **Context managers instead of manual try/finally.** try/finally is correct but easy to forget
  or get wrong, especially with several resources. A context manager puts setup and teardown in
  one tested place, and `with` makes forgetting impossible.
- **Injected `sleep`.** `retry` takes `sleep` as a parameter with `time.sleep` as the default.
  Tests pass a fake that records delays, so a test of five retries runs in microseconds and can
  assert the exact schedule. This is dependency injection applied to time.

### Variants you will meet later

- `functools.cache` and `functools.lru_cache` are memoizing decorators (Exercise 2 builds one).
- `tenacity` (04.06) is a production retry library with jitter, maximum delays, and stop rules.
- `@app.get("/tickets")` in FastAPI (01.09) is a decorator factory that registers a route and
  returns the function unchanged.
- `@tool` in agent frameworks and MCP servers (Modules 07 and 10) reads the function's name,
  docstring, and type hints, which is why `functools.wraps` matters.
- `async with` and `@asynccontextmanager` (01.07) are the async versions of context managers.
- `contextlib.ExitStack` manages a variable number of context managers in one `with`, and
  `contextlib.suppress(KeyError)` is a ready-made suppressing context manager.

### Failure modes and limits

- **Retrying a non-idempotent call.** An operation is **idempotent** if doing it twice has the
  same effect as doing it once. If a "charge the card" request timed out after the server
  processed it, a retry charges twice. Only retry idempotent operations, or use an idempotency
  key the server understands.
- **Retrying permanent errors.** A 400 or a `ValueError` fails the same way every time, so
  retries only add delay and cost.
- **Decorator side effects at import time.** Decorators run when the `def` runs, usually at
  import. A decorator that opens a connection or reads a file slows every import and can fail
  before your program starts.
- **Wrong decorator order.** The outer decorator sees everything the inner one does. Timing
  outside retry measures the total; timing inside retry measures each attempt.
- **Teardown outside `finally`.** In a `@contextmanager` function, cleanup written after `yield`
  without `try/finally` is skipped when the block raises.

### Check your understanding

1. With `@retry(attempts=4, base_delay=0.5)` and a call that always fails, what are the waits and the total time spent sleeping?

   <details><summary>Answer</summary>

   0.5 s, 1.0 s, and 2.0 s after failures 1, 2, and 3; the fourth failure is re-raised. Total:
   3.5 s, which matches 0.5 × (2³ − 1) = 0.5 × 7 = 3.5.

   </details>

2. In `@timed` over `@retry(...)`, which function object is bound to the name `get_rate` after the definition runs?

   <details><summary>Answer</summary>

   The wrapper returned by `timed`, which wraps the retry wrapper, which wraps the original.
   `functools.wraps` makes it report the name `get_rate`, but `get_rate.__wrapped__` is the
   retry wrapper.

   </details>

3. Why does `make_rate_limiter` need `nonlocal calls`, while a version that appends to a list `calls = []` would not?

   <details><summary>Answer</summary>

   `calls += 1` is an assignment, and an assignment creates a local variable unless declared
   `nonlocal`. `calls.append(...)` only mutates the existing list object, which the closure can
   read without rebinding the name.

   </details>

4. If `CallBudget.__exit__` returned `False`, what would happen after the fourth `spend()`?

   <details><summary>Answer</summary>

   `__exit__` would still run and print the usage line, but the `RuntimeError` would continue
   up the stack. The line after the `with` block would not run.

   </details>

5. With jitter `delay * random.uniform(0.5, 1.5)`, what is the range of possible waits after the third failure with `base_delay=0.02`?

   <details><summary>Answer</summary>

   The un-jittered delay is 0.02 × 2² = 0.08 s, so the wait is between 0.04 s and 0.12 s.

   </details>

## Code Walkthrough

- `make_rate_limiter(max_calls)` returns `allow()`, a closure that counts calls. The demo prints its captured variables from `allow.__closure__`.
- `retry(...)` takes the `sleep` function as a parameter (default `time.sleep`). Tests pass a fake `sleep` that records delays instead of waiting, which is dependency injection applied to time.
- `FlakyCarrierAPI` fails a seeded random half of its calls, so the run is reproducible: two failures, then success on the third attempt.
- `retry(attempts=3, base_delay=0.01)(always_down.rate)` applies a decorator without `@` syntax, which shows that decorators are ordinary calls.
- `temporary_env` saves the old environment values and restores them in `finally`, even if the block raises.
- `CallBudget.__exit__` returns `True` only for `RuntimeError`, so exceeding the budget is suppressed and any other error still propagates.

## Run It

```bash
uv run python modules/01-python-for-developers/03-functions-decorators-context-managers/main.py
```

Output (captured in CI; timings vary):

```text
[Step 1] Positional-only, keyword-only, *args and **kwargs
------------------------------------------------------------------------
  shipping_quote(2.5, 'domestic') 10.38
  ... express=True             18.68
  express passed positionally  TypeError: shipping_quote() takes 2 positional arguments but 3 were given
  log_event(...)               refund T-10042 amount=59.95 by=agent-7

[Step 2] Closures remember state
------------------------------------------------------------------------
  three calls to allow()       [True, True, False]
  captured variables           {'calls': 3, 'max_calls': 2}

[Step 3] Decorators: @timed and @retry around a flaky API
------------------------------------------------------------------------
    [retry] attempt 1 failed (carrier API reset the connection); waiting 0.02s
    [retry] attempt 2 failed (carrier API reset the connection); waiting 0.04s
    [timed] get_rate took 90.4 ms
  get_rate('international')    19.0
  upstream calls made          3
  wrapped name and doc         ('get_rate', 'Fetch the carrier base rate for a zone.')
    [retry] attempt 1 failed (carrier API reset the connection); waiting 0.01s
    [retry] attempt 2 failed (carrier API reset the connection); waiting 0.02s
  after 3 attempts             gave up: carrier API reset the connection

[Step 4] Context managers guarantee cleanup
------------------------------------------------------------------------
  GENAI_PROVIDER before        <unset>
  inside with-block            anthropic
  GENAI_PROVIDER after         <unset>
    [budget] used 4/3 calls; error: RuntimeError
  code after the with-block runs yes, the RuntimeError was suppressed
```

## Experiment

1. Swap the decorator order to `@retry` above `@timed`. How many `[timed]` lines appear now, and why?
2. Remove `@functools.wraps(func)` from `timed` and print `get_rate.__name__` and `get_rate.__doc__`.
3. Change `FlakyCarrierAPI(failure_rate=0.5, seed=7)` to `seed=3`. Predict whether 5 attempts are still enough, then run it.
4. Make `CallBudget.__exit__` return `False`. What happens to the line after the `with` block?
5. Add random jitter to `retry`: `delay * random.uniform(0.5, 1.5)`. Why does jitter help when 1,000 clients fail at the same moment?

## Exercises

Open `exercises.py`.

1. **Easy:** `make_id_generator(prefix)`: a closure that returns `T-0001`, `T-0002`, and so on.
2. **Medium:** `@memoize`: cache results and expose `hits` and `misses` counters. This is how `functools.cache` works.
3. **Hard:** `collect_errors(*kinds)`: a context manager that suppresses and collects the given exception types and re-raises everything else.

```bash
uv run pytest modules/01-python-for-developers/03-functions-decorators-context-managers --target=exercises
```

## Common Pitfalls

- **Forgetting `functools.wraps`.** Decorated functions lose their names and docstrings.
- **Retrying everything.** Retrying a `ValueError` or an HTTP 400 only wastes time and money. Retry transient errors only.
- **Retrying without a bound or backoff.** That turns an outage into a self-inflicted denial of service.
- **Retrying a call that is not idempotent.** A timed-out "create order" request may have succeeded on the server, so a retry creates a second order. Retry only operations that are safe to repeat.
- **Late binding in closures.** `[lambda: i for i in range(3)]` gives three functions that all return 2, because they read `i` when called. Bind it with a default (`lambda i=i: i`).
- **Swallowing exceptions in `__exit__`.** Returning a truthy value by accident hides real errors.

## Industry Reality Check

- **Established:** decorators for retries, caching, timing, auth, and routing, and context managers for resources. Libraries such as `tenacity` (used in 04.06) give you production-grade retry decorators.
- **Emerging:** decorators as the main way to declare AI building blocks. `@tool` in agent frameworks and MCP servers turns a typed function into something an LLM can call (Modules 07 and 10).
- **Likely hype:** "decorator magic" that hides control flow. If a decorator changes what a function returns, or swallows its errors, the code becomes hard to debug. Keep decorators thin and predictable.

## Key Takeaways

- `/` marks positional-only parameters, `*` marks keyword-only ones, and `*args`/`**kwargs` collect the rest.
- Closures keep state between calls. Use `nonlocal` to rebind captured variables.
- A decorator is `f = decorator(f)`. A decorator with arguments is a factory that returns a decorator. Always use `functools.wraps`.
- Retry only transient errors, with bounded attempts and exponential backoff.
- Context managers guarantee teardown. `@contextmanager` plus `try/finally` is the shortest correct form.

## Go Deeper

- 📄 **PEP 318: Decorators for Functions and Methods** (Intermediate). The original design and the reasoning behind the `@` syntax. [peps.python.org](https://peps.python.org/pep-0318/)
- 🛠 **contextlib**, Python documentation (Intermediate). `contextmanager`, `ExitStack`, `suppress`, and other context manager utilities. [docs.python.org](https://docs.python.org/3.12/library/contextlib.html)
- 🛠 **functools**, Python documentation (Intermediate). `wraps`, `cache`, `lru_cache`, `partial`: tools for working with functions. [docs.python.org](https://docs.python.org/3.12/library/functools.html)
- 📄 **Exponential Backoff And Jitter**, Marc Brooker, AWS Architecture Blog (Intermediate). Why jitter matters, with simulations; the basis for 04.06. [aws.amazon.com](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)

## Next

[01.04 — Classes, Dataclasses, Protocols, Type Hints, and mypy](../04-classes-protocols-type-hints/README.md)
