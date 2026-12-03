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

## The Big Idea (Plain English)

Testing is a fire drill. You don't wait for a real fire (a real customer, a real outage) to
learn whether the alarm works. You create a safe, controlled emergency (a fake clock that says
three hours have passed, a fake pager), pull the alarm, and check that everyone did their job.

## Where You've Seen This

Every lesson in this course has a `test_lesson.py` that runs in CI without a model, network, or
API key, thanks to the techniques in this lesson. From Module 04 on, the LLM itself is replaced
by `FakeLLM`, a scripted test double, the same way this lesson replaces a pager with a `Mock`.
Production LLM apps go further and build **evaluation suites** on pytest (Module 12), which
check answer quality with real models.

## How It Actually Works

### Anatomy of a test run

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

### Fixtures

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

### Parametrize the boundaries

```python
@pytest.mark.parametrize(("elapsed", "breached"), [(29, False), (30, False), (31, True)],
                         ids=["before", "exactly-at-deadline", "after"])
```

Off-by-one errors live at the boundary. "Is a ticket answered at exactly 30 minutes
breached?" is a business decision, and this test records it.

### Mocks

```python
notifier.send.assert_called_once_with("#support-leads", "T-10042 breached its high SLA")
notifier.send.assert_not_called()
pager.page.side_effect = [ConnectionError("pager down"), None]  # fail, then succeed
pager.page.call_args_list  # every call, in order
```

Mock **collaborators** (things your code calls), not the code under test. Mock at boundaries
you own (your `Notifier` Protocol) rather than deep inside third-party libraries.

### Designing for testability

`Escalator` receives its `notifier` and `clock` as constructor arguments. A test passes
`lambda: CREATED + timedelta(hours=3)` as the clock to jump three hours ahead instantly. If the
class called `datetime.now()` directly, testing it would mean waiting three real hours, or
patching the `datetime` module. Inject what's nondeterministic: time, randomness, network, and
LLMs.

### Async tests

With `asyncio_mode = "auto"` (set in this repo's `pyproject.toml`), `async def test_...`
functions just work. pytest-asyncio runs each one in an event loop. 01.07's tests use this.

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
