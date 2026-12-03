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

A decorator is gift wrapping: the present inside doesn't change, but now it comes with a bow, a
card, and a "fragile" sticker. A context manager is a hotel room. Check-in sets it up, you use
it, and check-out cleans it up even if you leave in a hurry.

## Where You've Seen This

Every LLM API call in production goes through some form of `@retry` with exponential backoff,
because model providers return rate-limit (429) and overload (5xx) errors under load. Tracing
libraries (Module 12) decorate functions to record spans. Web frameworks register routes with
decorators (`@app.get("/tickets")` in 01.09). Database sessions and temporary configuration use
context managers.

## How It Actually Works

### Parameters

```python
def shipping_quote(weight_kg, /, zone, *, express=False): ...
```

- Parameters before `/` are positional-only, so callers can't depend on their names.
- Parameters after `*` are keyword-only, so callers must write `express=True`, which makes call sites readable.
- `*args` gathers extra positional arguments into a tuple. `**kwargs` gathers extra keyword arguments into a dict. In a call, `f(*items, **options)` unpacks them.

### Closures and `nonlocal`

An inner function can read variables of the enclosing function even after the enclosing call
has returned; Python keeps them in "cells" (`fn.__closure__`). To **rebind** such a variable,
declare it `nonlocal`. Mutating it (for example `items.append(...)`) doesn't need `nonlocal`.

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

The type hints `def timed[**P, R](func: Callable[P, R]) -> Callable[P, R]` use Python 3.12's
generic syntax. `P` (a ParamSpec) captures the wrapped function's parameters, so type checkers
still check calls to the decorated function. 01.04 covers type hints.

### Exponential backoff

After failure *n*, wait `base_delay × 2^(n-1)`: 0.02 s, 0.04 s, 0.08 s, and so on. Doubling
backs off fast enough to relieve an overloaded service and gives up after a bounded number of
attempts. Production code also adds random **jitter**, so that many clients that fail at the
same moment don't all retry at the same moment. Module 04.06 adds it. Retry only errors that
can succeed on a second try (connection resets, timeouts, 429, 503), never validation errors.

### Context managers

`with X as y:` calls `X.__enter__()` and binds the result to `y`. When the block ends, normally
or by exception, it calls `X.__exit__(exc_type, exc, traceback)`. If `__exit__` returns `True`,
the exception is **suppressed**. Use that sparingly and deliberately. `@contextmanager` turns a
generator into a context manager: code before `yield` is setup, and code in `finally:` is
teardown.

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
