# 01.08 — Testing with pytest
> Prerequisites: [01.07](../07-asyncio-and-concurrency/README.md) | Time: 1 h | Requires: local
> Library versions: pytest 9.2, pytest-asyncio 1.5, `unittest.mock` (standard library)

## Learning Objectives

You will be able to:

1. Write pytest tests with plain `assert`, and read pytest's failure report.
2. Use fixtures (including `yield` teardown and the built-in `tmp_path` and `monkeypatch`) to set up test state.
3. Use `@pytest.mark.parametrize` to cover boundaries with one test function.
4. Replace collaborators with `unittest.mock.Mock` and assert on how they were called.
5. Design code for testability by injecting clocks, notifiers, and clients.

## Connecting to What You Know

pytest is an xUnit-style test runner with less ceremony:

- Tests are plain functions named `test_*` in files named `test_*.py`. There's no base class and no `assertEquals`: a bare `assert` is rewritten by pytest to print both sides when it fails.
- **Fixtures** are dependency injection for tests. A test names a fixture as a parameter, and pytest builds it, passes it in, and tears it down. Fixtures can depend on other fixtures, and their scope (function, module, session) controls reuse.
- **Mocks** are test doubles that record calls. `Mock(spec=SomeClass)` only allows methods `SomeClass` actually has.

If you have used a DI container in a web framework, you already know the fixture model: a
container resolves a graph of providers, gives each consumer what it asked for, and disposes
of scoped objects at the end of the scope. pytest is that container, and "the end of the
scope" is usually "the end of one test". If you have used table-driven tests, you already know
parametrization: one test body, many rows of inputs and expected outputs.

## The Big Idea (Plain English)

Testing is a fire drill. You don't wait for a real fire (a real customer, a real outage) to
learn whether the alarm works. You create a safe, controlled emergency (a fake clock that says
three hours have passed, a fake pager), pull the alarm, and check that everyone did their job.

Walk the drill through step by step. First, someone sets the stage: they put a smoke machine
in the corridor and tell the front desk it is a drill. That is a **fixture**, the setup that
puts the world into a known state. Second, the drill itself runs: the alarm goes off and people
react. That is the test body. Third, an observer with a clipboard checks what happened: did the
alarm ring, did the floor warden call the right number exactly once? That is an assertion, and
the "right number was called once" check is what a **mock** lets you verify. Fourth, someone
turns off the smoke machine and tells the front desk the drill is over, even if the drill went
badly. That is fixture **teardown**. You can also run the same drill at 2 a.m., at noon, and at
the exact minute the shift changes, because the boundary minute is where confusion happens.
That is parametrization.

The analogy breaks down in two places. A real fire drill is expensive, so you run it twice a
year; a test costs milliseconds, so you run hundreds on every commit. And a fire drill tests
people who can improvise. A test checks code that does exactly what it says, so a test can only
catch the cases you thought to stage. If nobody stages "the pager is down", nobody learns what
happens when the pager is down.

## Where You've Seen This

Every lesson in this course has a `test_lesson.py` that runs in CI without a model, network, or
API key, thanks to the techniques in this lesson. From Module 04 on, the LLM itself is replaced
by `FakeLLM`, a scripted test double, the same way this lesson replaces a pager with a `Mock`.
Production LLM apps go further and build **evaluation suites** on pytest (Module 12), which
check answer quality with real models.

## How It Actually Works

### The problem

Look at the `Escalator` class in `main.py`. It must post a message to `#support-leads` when a
ticket misses its first-response deadline. Without the tools in this lesson, testing it means
one of three bad options. You could wait three real hours for a "high" ticket to breach. You
could let it post to the real chat channel during CI, which spams colleagues and fails whenever
the network is down. Or you could skip the test, and the first person to find out that the
deadline check uses `>=` instead of `>` is a customer. Every one of those failures has the
same root: the code under test is wired to things the test can't control (the clock, the
network, the environment, the file system).

pytest solves the "how do I run and report tests" part. Fixtures, mocks, and dependency
injection solve the "how do I control the world around the code" part.

### Intuition, built step by step

**Step 1: a test is a function that raises on failure.** pytest finds functions named
`test_*` and calls them. If the function returns, the test **passes**. If it raises any
exception, the test **fails**. `assert x == y` is just a convenient way to raise
`AssertionError`.

**Step 2: pytest makes `assert` informative.** A plain `assert actual == expected` in Python
only tells you "AssertionError". pytest performs **assertion rewriting**: when it imports a test
module, it rewrites each `assert` statement so that, on failure, it reports the values of both
sides and a diff. That is why the Run It output shows
`Differing items: {'T-10043': 'medium'} != {'T-10043': 'urgent'}` instead of a bare error.
Rewriting applies to test files and `conftest.py`, not to the code under test.

**Step 3: tests need setup, so tests declare what they need.** Instead of a `setUp` method,
a test lists parameter names. Each name refers to a **fixture**, a function decorated with
`@pytest.fixture` whose return value is passed in. pytest matches by name, the same way a DI
container matches by type.

**Step 4: some setup needs cleanup.** A fixture that uses `yield` instead of `return` splits
into two halves. Code before `yield` is setup. The yielded value goes to the test. Code after
`yield` is teardown, and pytest runs it after the test finishes, pass or fail.

**Step 5: the same test, many inputs.** `@pytest.mark.parametrize` turns one function into
several **test cases**, one per row of arguments. pytest reports, selects, and re-runs each case
independently.

**Step 6: replace what you can't control.** A **test double** is any object that stands in
for a real collaborator. A **mock** is a test double that records every call made to it, so
you can assert afterwards on what was called and with which arguments. You inject the double
through the constructor (dependency injection) so the code under test never knows the
difference.

### Precise definition: what pytest does, in order

```mermaid
flowchart LR
    C[collect test_*.py files] --> E[expand parametrize into cases]
    E --> F[for each case: build the fixtures it names]
    F --> R[run the test body]
    R --> T[run fixture teardown after yield]
    T --> REP[report PASSED / FAILED / SKIPPED]
```

*What to notice:* the demo file has 8 test functions but 13 test **cases**, because
parametrization multiplies them.

1. **Collection.** pytest walks the given paths, imports every `test_*.py` file (with
   assertion rewriting), and records every `test_*` function. Each recorded test has a
   **node ID** such as `test_sla.py::test_breach_boundary[after]`: file, function, and, for
   parametrized tests, the case ID in brackets. You can pass a node ID on the command line to
   run exactly one case.
2. **Parametrize expansion.** For a function decorated with
   `@pytest.mark.parametrize(names, rows, ids=...)`, pytest creates one case per row. `names`
   is a tuple of parameter names, `rows` is a list of tuples of values, and `ids` (optional)
   is a list of readable labels. Without `ids`, pytest builds a label from the values joined
   by `-`, such as `urgent-30`.
3. **Fixture resolution.** For each case, pytest reads the function's parameter names. Names
   supplied by parametrize get their row values. Every other name must match a fixture,
   looked up first in the test file, then in `conftest.py` files from the test's folder
   upwards, then in plugins and built-ins. A fixture can itself request other fixtures, so
   this forms a **dependency graph** that pytest resolves depth-first.
4. **Scope.** Each fixture has a **scope**: `function` (default, rebuilt for every test),
   `class`, `module`, `package`, or `session` (built once for the whole run). A wider-scoped
   fixture is cached and reused until its scope ends. A fixture may only depend on fixtures of
   the same or wider scope; a session fixture can't use a function fixture.
5. **Execution.** pytest calls the test with the resolved arguments and records the outcome:
   passed, failed (an exception in the test body), or **error** (an exception in fixture setup
   or teardown, which means the test never got a fair run).
6. **Teardown.** When a scope ends, pytest resumes every `yield` fixture of that scope in
   reverse order of creation (last built, first torn down), like unwinding a stack of
   context managers.
7. **Report and exit code.** pytest prints a line per case (with `-v`), a failure section with
   rewritten assertion details, and a summary. The process exit code is 0 if everything
   passed, 1 if any test failed, and other small numbers for problems such as "no tests were
   collected" (5) or a usage error (4). CI uses the exit code.

### Worked example by hand

#### Counting the cases

Here are the 8 test functions in `TEST_MODULE` and how many cases each produces:

| # | Function | Parametrize rows | Cases |
|---|---|---|---|
| 1 | `test_deadline_per_priority` | 4 (`urgent`, `high`, `medium`, `low`) | 4 |
| 2 | `test_unknown_priority_is_rejected` | none | 1 |
| 3 | `test_breach_boundary` | 3 (`before`, `exactly-at-deadline`, `after`) | 3 |
| 4 | `test_escalator_notifies_once_breached` | none | 1 |
| 5 | `test_escalator_stays_quiet_in_time` | none | 1 |
| 6 | `test_channel_from_environment` | none | 1 |
| 7 | `test_report_written_to_tmp_path` | none | 1 |
| 8 | `test_deliberately_failing_to_show_the_report` | none | 1 |
| | **Total** | | **4 + 1 + 3 + 5 × 1 = 13** |

The percentages in the Run It output are each case's position divided by 13, rounded down.
Case 1 is 1/13 ≈ 7.7%, shown as `[  7%]`. Case 7 is the second boundary case, 7/13 ≈ 53.8%,
shown as `[ 53%]`. Case 13 is the deliberate failure at `[100%]`.

#### Expanding one parametrize

```python
@pytest.mark.parametrize(
    ("elapsed", "breached"),
    [(29, False), (30, False), (31, True)],
    ids=["before", "exactly-at-deadline", "after"],
)
def test_breach_boundary(elapsed, breached):
    assert sla.is_breached(CREATED, "urgent", CREATED + timedelta(minutes=elapsed)) is breached
```

pytest turns this into three calls. Trace each one against `is_breached`, which returns
`now > response_deadline(...)`, and the urgent target of 30 minutes. `CREATED` is 09:00, so the
deadline is 09:30.

| Case ID | `elapsed` | `now` | `now > 09:30` | `breached` expected | Result |
|---|---|---|---|---|---|
| `before` | 29 | 09:29 | False | False | pass |
| `exactly-at-deadline` | 30 | 09:30 | False | False | pass |
| `after` | 31 | 09:31 | True | True | pass |

The middle row is the one that matters. If someone changes `>` to `>=`, only
`exactly-at-deadline` fails, and its ID tells you exactly which business rule broke. The test
also uses `is breached` rather than `== breached`, so returning a truthy non-boolean such as
`1` would fail too.

#### Tracing fixture setup and teardown

Take `test_escalator_stays_quiet_in_time(notifier, frozen_clock)`. Both fixtures have function
scope and neither depends on the other, so pytest builds them in parameter order and tears
them down in reverse.

```mermaid
sequenceDiagram
    participant P as pytest
    participant N as notifier fixture
    participant C as frozen_clock fixture
    participant T as test body
    P->>N: call notifier()
    N-->>P: Mock(spec=Notifier)
    P->>C: call frozen_clock() up to yield
    C-->>P: lambda returning CREATED
    P->>T: run with (mock, clock)
    T-->>P: returns (pass) or raises (fail)
    P->>C: resume after yield: now.clear()
    P->>N: nothing to tear down (plain return)
```

*What to notice:* teardown runs in reverse order of setup, and it runs even when the test body
raises.

Step by step:

1. pytest calls `notifier()`. It returns a new `Mock(spec=sla.Notifier)` with no recorded calls.
2. pytest calls `frozen_clock()`. It creates `now = {"value": CREATED}` and pauses at `yield`,
   handing the test a lambda that returns `now["value"]`.
3. The test builds `Escalator(notifier, clock=frozen_clock)` and calls
   `check("T-1", CREATED, "low")`. The low target is 1,440 minutes, the clock says 0 minutes
   have passed, so `is_breached` returns False and `check` returns False without calling
   `send`. `notifier.send.assert_not_called()` passes.
4. pytest resumes `frozen_clock` after `yield` and runs `now.clear()`.
5. `notifier` used `return`, so it has no teardown. The mock is garbage-collected.

The next test that asks for `notifier` gets a brand-new mock with zero recorded calls. This is
what function scope buys you: no state leaks between tests.

#### Tracing a mock

In `test_escalator_notifies_once_breached`, the clock returns 12:00 for a ticket created at
09:00 with "high" priority (120 minutes, deadline 11:00). `check` calls
`notifier.send("#support-leads", "T-10042 breached its high SLA")`. The mock records that call
in `notifier.send.call_args_list`. Then `assert_called_once_with(...)` checks two things: the
call count is exactly 1, and the single call's arguments equal the expected ones. If `check`
had sent the message twice, or to `#pager`, the assertion would fail with both versions printed.

### The tools in detail

#### Fixtures

```python
@pytest.fixture
def notifier():
    return Mock(spec=sla.Notifier)


def test_escalator_notifies_once_breached(notifier):  # injected by name
    ...
```

Built-in fixtures used here:

| Fixture | Gives you |
|---|---|
| `tmp_path` | a fresh temporary directory (`pathlib.Path`) per test |
| `monkeypatch` | `setenv`, `setattr`, `delenv`, all undone after the test |
| `capsys` | captured stdout and stderr (every lesson's `test_main_runs` uses it) |

Shared fixtures go in `conftest.py`, which pytest discovers automatically. This repo's root
`conftest.py` provides `lesson`, `exercises`, `fake_llm`, and the `--target` option.

`monkeypatch` is itself a `yield` fixture. Each `setenv` or `setattr` call records the old
value, and teardown restores it. In `test_channel_from_environment`, the variable
`SLA_ESCALATION_CHANNEL` is `#pager` only for the duration of that one test. Setting
`os.environ` directly would leak into every later test in the run.

#### Parametrize the boundaries

```python
@pytest.mark.parametrize(("elapsed", "breached"), [(29, False), (30, False), (31, True)],
                         ids=["before", "exactly-at-deadline", "after"])
```

Off-by-one errors live at the boundary. "Is a ticket answered at exactly 30 minutes
breached?" is a business decision, and this test records it.

A good rule for choosing rows: one value just below the boundary, one exactly on it, and one
just above. For a set of categories (the four priorities), one row per category. For invalid
input, a separate test with `pytest.raises`, as `test_unknown_priority_is_rejected` does.
`pytest.raises(ValueError, match="unknown priority")` passes only if the block raises that
exception type and the message matches the regular expression.

#### Mocks

```python
notifier.send.assert_called_once_with("#support-leads", "T-10042 breached its high SLA")
notifier.send.assert_not_called()
pager.page.side_effect = [ConnectionError("pager down"), None]  # fail, then succeed
pager.page.call_args_list  # every call, in order
```

Mock **collaborators** (things your code calls), not the code under test. Mock at boundaries
you own (your `Notifier` Protocol) rather than deep inside third-party libraries.

A `Mock` creates attributes on demand: `m.anything` returns another mock. That is convenient
and dangerous, because a typo such as `m.sned(...)` silently succeeds. `spec=sla.Notifier`
restricts attributes to those the class defines, so the typo raises `AttributeError`.
`side_effect` controls what a call does: an exception instance is raised, a list is consumed
one item per call, and a function is called with the same arguments. Exercise 3 uses a list
to make the pager fail once and then succeed.

#### Designing for testability

`Escalator` receives its `notifier` and `clock` as constructor arguments. A test passes
`lambda: CREATED + timedelta(hours=3)` as the clock to jump three hours ahead instantly. If the
class called `datetime.now()` directly, testing it would mean waiting three real hours, or
patching the `datetime` module. Inject what's nondeterministic: time, randomness, network, and
LLMs.

The default `clock=datetime.now` keeps production call sites short: real code writes
`Escalator(slack_notifier)` and never thinks about clocks. This is the same "constructor
injection with sensible defaults" pattern you use for HTTP clients and repositories.

#### Async tests

With `asyncio_mode = "auto"` (set in this repo's `pyproject.toml`), `async def test_...`
functions just work. pytest-asyncio runs each one in an event loop. 01.07's tests use this.

### Why it is designed this way

- **Plain `assert` instead of assertion methods.** A family of methods (`assertEqual`,
  `assertIn`, `assertGreater`, ...) has to be learned and still can't cover every comparison.
  Rewriting the one built-in statement gives detailed failure output for any expression.
- **Fixtures by name instead of `setUp`/`tearDown` methods.** A shared `setUp` builds
  everything for every test in a class, even objects a test doesn't use, and pushes tests into
  class hierarchies. Named fixtures build only what each test asks for, compose freely across
  files, and keep setup next to its own teardown.
- **`yield` instead of separate teardown functions.** Setup and teardown share local variables
  and sit in one place, exactly like a `with` block. You can't forget to pair them.
- **Injection instead of patching.** `unittest.mock.patch` can replace a name inside a module
  at test time, and you will need it for code you don't control. But patching depends on
  *where* a name is looked up (`patch("sla.datetime")`, not `patch("datetime.datetime")`), and it
  breaks silently when imports move. A constructor argument is an explicit, typed seam that
  survives refactoring.

### Variants and related ideas

- **Stubs and fakes.** A **stub** returns canned answers and records nothing. A **fake** is a
  working, simplified implementation, such as an in-memory repository. `FakeLLM` from Module
  04 onward is a fake: it returns scripted replies and records prompts.
- **Fixture factories.** A fixture can return a function (`make_ticket(priority="high")`) when
  tests need several similar objects with small differences.
- **Markers.** `@pytest.mark.skip`, `skipif`, `xfail`, and custom markers such as
  `integration` let you select or exclude groups of tests (`-m "not integration"`).
- **Property-based testing.** Instead of listing rows, a library generates hundreds of inputs
  from a description ("any datetime, any priority") and checks an invariant. Useful for
  parsers and numeric code.
- **Evaluation suites.** Module 12 uses pytest to score LLM outputs on a dataset and fail CI
  when a quality metric drops below a threshold. Same runner, statistical assertions.

### Failure modes and limits

- **Errors versus failures.** If a fixture raises before its `yield`, pytest reports `ERROR`,
  not `FAILED`, and the test body never ran. Fix the setup first.
- **Leaky wide-scoped fixtures.** A `session` fixture that returns a mutable object (a list, a
  database) shares state across every test. One test's writes become another test's input, and
  the suite passes or fails depending on order. Keep mutable fixtures at function scope.
- **`spec` checks names, not signatures.** `Mock(spec=Notifier)` rejects `sned`, but accepts
  `send()` with the wrong number of arguments. `unittest.mock.create_autospec` also checks
  call signatures.
- **Mocks that mirror the implementation.** If a test asserts on every internal call, any
  refactor breaks it even when behavior is unchanged. Assert on outcomes at the boundary.
- **Tests only cover what you stage.** Exercise 3 asks you to handle a failing pager because
  nobody would test it otherwise. Coverage tools show lines that ran, not cases you forgot.

### Check your understanding

1. A file has 3 test functions. One is parametrized with 5 rows, one with 2 rows, and one is
   not parametrized. How many cases does pytest collect?

   <details><summary>Answer</summary>

   5 + 2 + 1 = 8 cases. Each parametrize row becomes its own case with its own node ID.

   </details>

2. A test requests fixtures `db` and `client`, in that order. Both are function-scoped `yield`
   fixtures that don't depend on each other. In what order do their four halves run?

   <details><summary>Answer</summary>

   `db` setup, `client` setup, the test body, `client` teardown, `db` teardown. Setup follows
   parameter order and teardown runs in reverse, like nested `with` blocks.

   </details>

3. Someone changes `is_breached` to use `>=`. Which case or cases fail, and what does that tell
   the reviewer?

   <details><summary>Answer</summary>

   Only `test_breach_boundary[exactly-at-deadline]` fails, because 09:30 >= 09:30 is True but
   the test expects False. The case ID points straight at the business rule that changed.

   </details>

4. Why does the `notifier` fixture use `Mock(spec=sla.Notifier)` instead of a bare `Mock()`?

   <details><summary>Answer</summary>

   A bare `Mock` invents any attribute you touch, so a misspelled method call in the code under
   test would pass silently. With `spec`, accessing an attribute the `Notifier` class doesn't
   define raises `AttributeError`.

   </details>

5. Why does `Escalator` take a `clock` argument instead of calling `datetime.now()`?

   <details><summary>Answer</summary>

   So a test can control time. Passing a lambda that returns "three hours later" makes the
   breach path testable instantly and deterministically, without waiting or patching the
   `datetime` module.

   </details>

## Code Walkthrough

`main.py` writes two files to a temporary folder and runs pytest on them in a subprocess, so the
demo is isolated from this repository's own configuration:

- `SLA_MODULE`: `response_deadline`, `is_breached`, an environment-configured `escalation_channel`, and the `Escalator` class with injected dependencies.
- `TEST_MODULE`: every technique above, plus `test_deliberately_failing_to_show_the_report`, which compares two dicts so you can see the diff pytest prints.
- `run_pytest()` runs `python -m pytest -v` with `-p no:cacheprovider` (no `.pytest_cache` left behind) and returns the exit code and output.

## Run It

```bash
uv run python modules/01-python-for-developers/08-testing-with-pytest/main.py
```

Output (captured in CI; trimmed):

```text
[Step 2] Run pytest (one failure is intentional)
------------------------------------------------------------------------
  collecting ... collected 13 items

  test_sla.py::test_deadline_per_priority[urgent-30] PASSED                [  7%]
  test_sla.py::test_deadline_per_priority[high-120] PASSED                 [ 15%]
  ...
  test_sla.py::test_breach_boundary[exactly-at-deadline] PASSED            [ 53%]
  test_sla.py::test_breach_boundary[after] PASSED                          [ 61%]
  test_sla.py::test_escalator_notifies_once_breached PASSED                [ 69%]
  test_sla.py::test_escalator_stays_quiet_in_time PASSED                   [ 76%]
  test_sla.py::test_channel_from_environment PASSED                        [ 84%]
  test_sla.py::test_report_written_to_tmp_path PASSED                      [ 92%]
  test_sla.py::test_deliberately_failing_to_show_the_report FAILED         [100%]

  =================================== FAILURES ===================================
  >       assert actual == expected
  E       AssertionError: assert {'T-10042': '...43': 'medium'} == {'T-10042': '...43': 'urgent'}
  E
  E         Omitting 1 identical items, use -vv to show
  E         Differing items:
  E         {'T-10043': 'medium'} != {'T-10043': 'urgent'}
  ...
  ========================= 1 failed, 12 passed in 0.04s =========================

[Step 3] Read the result
------------------------------------------------------------------------
  pytest exit code             1 (0 = all passed, 1 = some failed)
  passed / failed              12 / 1
  The parametrized tests count once per parameter set, so 8 functions run 13 cases.
```

Useful commands for the rest of the course:

```bash
uv run pytest modules/01-python-for-developers -q          # one module
uv run pytest -k "sliding_windows" -v                       # tests matching a name
uv run pytest --lf                                          # only last failures
uv run pytest -x --pdb                                      # stop at first failure, open debugger
```

## Experiment

1. Fix the deliberately failing test in `TEST_MODULE`, run `main.py`, and confirm the exit code becomes 0.
2. Change `(30, False)` to `(30, True)` in the boundary test. Which fails, the code or the test? Who decides?
3. Remove `spec=sla.Notifier` from the `notifier` fixture and add `notifier.sned("x", "y")` (note the typo) in a test. Does it fail? Add `spec` back and try again.
4. Run this repository's whole suite with `uv run pytest -q --durations=5`. Which tests are slowest?

## Exercises

Open `exercises.py`. Each function is written to be easy to test, and `test_lesson.py` shows how.

1. **Easy:** `minutes_left(ticket, now)`.
2. **Medium:** `breached(tickets, now)`: sorted by most overdue.
3. **Hard:** `BreachMonitor.poll(tickets)`: page once per breach, survive pager failures, and retry later. The tests use a controllable clock fixture and a `Mock` with `side_effect`.

```bash
uv run pytest modules/01-python-for-developers/08-testing-with-pytest --target=exercises
```

Bonus: write two more tests of your own in `test_lesson.py` for edge cases the provided tests miss.

## Common Pitfalls

- **Testing implementation details.** Assert on behavior (return values, calls at a boundary), not private attributes.
- **Over-mocking.** If a test mocks everything, it only checks that the mocks were wired up. Prefer fakes with real behavior, such as an in-memory repository.
- **Hidden time and randomness.** `datetime.now()` and unseeded `random` inside logic make tests flaky. Inject them.
- **Tests that depend on order or shared state.** Each test should pass alone (`pytest -k name`) and in any order.
- **Network in unit tests.** Mark such tests (`@pytest.mark.integration`) and skip them by default, as this repo does.
- **Patching the wrong name.** `patch("datetime.datetime.now")` fails, and `patch("other_module.thing")` has no effect if your module did `from other_module import thing`. Patch the name where the code under test looks it up, or better, inject it.
- **Asserting on a mock without checking it was called.** `notifier.send.called` is a boolean attribute; forgetting `assert` in front of it, or writing `notifier.send.assert_called_once` without parentheses, checks nothing.

## Industry Reality Check

- **Established:** pytest is the standard Python test runner. Fixtures, parametrization, and mocks are everyday tools.
- **Emerging:** pytest-based LLM evaluation suites that score model outputs against datasets, with thresholds in CI (Module 12). They complement unit tests; they don't replace them.
- **Likely hype:** "AI writes your tests now." Generated tests often assert whatever the code currently does, bugs included. Boundary decisions like "30 minutes exactly" still need a person.

## Key Takeaways

- pytest tests are plain functions with plain `assert`. Failure reports show both sides of the comparison.
- Fixtures are dependency injection for tests, and `yield` fixtures clean up after themselves.
- Parametrize the boundary cases, and give them readable `ids`.
- Mock collaborators at boundaries you own, using `spec=` to catch typos.
- Inject time, randomness, network, and LLMs so tests stay fast and deterministic.

## Go Deeper

- 🛠 **pytest: How to use fixtures**, pytest documentation (Intermediate). Scopes, `yield` teardown, `conftest.py`, and factories. [docs.pytest.org](https://docs.pytest.org/en/stable/how-to/fixtures.html)
- 🛠 **pytest: Parametrizing tests**, pytest documentation (Beginner). `parametrize`, `ids`, and stacking. [docs.pytest.org](https://docs.pytest.org/en/stable/how-to/parametrize.html)
- 🛠 **unittest.mock: getting started**, Python documentation (Intermediate). `Mock`, `patch`, `side_effect`, and call assertions. [docs.python.org](https://docs.python.org/3.12/library/unittest.mock-examples.html)
- 📄 **Mocks Aren't Stubs**, Martin Fowler (Intermediate). The difference between mocks, stubs, and fakes, and when each fits. [martinfowler.com](https://martinfowler.com/articles/mocksArentStubs.html)

## Next

[01.09 — HTTP Clients and APIs: httpx2 and FastAPI](../09-http-clients-and-fastapi/README.md)
