# 01.07 — asyncio and Concurrency
> Prerequisites: [01.06](../06-packaging-and-environments/README.md) | Time: 1 h 15 min | Requires: local
> Library versions: Python 3.12 standard library only (`asyncio`, `concurrent.futures`)

## Learning Objectives

You will be able to:

1. Explain the GIL and predict whether threads, processes, or asyncio will speed up a given workload.
2. Write `async def` functions and run them concurrently with `asyncio.gather` and `TaskGroup`.
3. Cap concurrency with `asyncio.Semaphore`, the standard way to respect API rate limits.
4. Apply timeouts with `asyncio.timeout`, and call blocking code from async code with `asyncio.to_thread`.
5. Handle failures and cancellation in concurrent code.

## Connecting to What You Know

- **Threads** are OS threads, as you know them, with one Python-specific rule: in standard CPython, the **global interpreter lock (GIL)** lets only one thread execute Python bytecode at a time. Threads still help when they spend their time *waiting*, because blocking I/O releases the GIL.
- **Processes** each have their own interpreter and GIL, so they run Python code truly in parallel. You pay for process startup and for pickling arguments and results between processes.
- **asyncio** is a single-threaded event loop with cooperative multitasking. Each `await` is a point where the coroutine yields control to the loop while it waits on I/O. If you have used futures/promises with an event loop, or non-blocking servers, it's the same model: `async def` returns a coroutine, and `await` suspends until a result is ready.

## The Big Idea (Plain English)

One chef (one thread) can run eight pots at once if the pots mostly simmer: start one, stir
another, check a third. That's asyncio. But if each dish needs constant chopping (CPU work),
one chef can only chop one thing at a time, however many pots there are. For that you need more
chefs in separate kitchens: processes.

## Where You've Seen This

LLM applications are dominated by waiting. A model call takes 0.5–30 seconds; an embedding
call, a vector search, or a tool call takes 50–500 ms. A RAG pipeline that rewrites a query
three ways (06.05) or an agent that calls four tools at once (07.03) should run those calls
concurrently. Providers enforce rate limits, so you also need to cap how many calls are in
flight. FastAPI (01.09, Module 14) serves many users at once using asyncio.

## How It Actually Works

### Which tool for which workload

| Workload | Threads | Processes | asyncio |
|---|---|---|---|
| Waiting on network/disk (LLM APIs, DBs, HTTP) | good | works, but heavy | **best**: thousands of concurrent waits, low overhead |
| Pure-Python CPU work (parsing, loops) | no speedup (GIL) | **parallel** | no speedup |
| Native-code CPU work (NumPy, PyTorch, tokenizers) | often parallel: these release the GIL | parallel | no speedup |
| Calling a blocking library from async code | `asyncio.to_thread` | — | — |

The measured numbers from this lesson's CI run (4 cores):

| | CPU-bound (4 tasks) | I/O-bound (8 × 0.2 s waits) |
|---|---|---|
| sequential | 0.47 s | 1.60 s |
| threads | 0.45 s | 0.20 s |
| processes | 0.20 s | — |
| asyncio | — | 0.20 s |

Processes gave about a 2.3× speedup on 4 cores, not 4×, because starting workers and moving
data between processes has a cost. Threads gave no speedup on CPU work, as the GIL predicts.

### The GIL, briefly

The GIL is a lock that a thread must hold to execute Python bytecode. It keeps the interpreter's
internals (such as reference counts) simple and fast, at the cost of parallel Python execution.
C extensions such as NumPy release it during heavy computation, and blocking I/O calls release
it while waiting. Python 3.13+ also offers an optional "free-threaded" build without the GIL.
It's still being adopted and isn't the default, so this course targets standard 3.12.

### The event loop

```mermaid
sequenceDiagram
    participant Loop as event loop
    participant A as fetch("1Z1")
    participant B as fetch("1Z2")
    Loop->>A: run until await
    A-->>Loop: waiting on socket
    Loop->>B: run until await
    B-->>Loop: waiting on socket
    Note over Loop: both waits overlap (~200 ms total)
    Loop->>A: data ready, resume
    A-->>Loop: return result
    Loop->>B: data ready, resume
    B-->>Loop: return result
```

*What to notice:* nothing runs in parallel. Waits overlap because each coroutine hands control
back at `await`. A coroutine that never awaits (a long CPU loop, or `time.sleep`) blocks
**everything**.

### The tools

- `asyncio.run(main())` starts the loop. Call it once, at the top of the program.
- `await asyncio.gather(*coros)` runs coroutines concurrently and returns results **in argument order**. By default the first exception propagates and the other tasks keep running.
- `async with asyncio.TaskGroup() as tg:` (3.11+) is structured concurrency: if one task fails, the others are cancelled, and every failure is raised together as an `ExceptionGroup`, handled with `except*`.
- `asyncio.Semaphore(n)` allows at most `n` holders. Wrap each call in `async with semaphore:` to cap concurrency.
- `async with asyncio.timeout(seconds):` cancels the block and raises `TimeoutError` when time runs out.
- `await asyncio.to_thread(blocking_fn, *args)` runs a blocking function in a worker thread so the loop stays responsive.

## Code Walkthrough

- `cpu_task` is a pure-Python arithmetic loop: no I/O, so it holds the GIL throughout.
- `blocking_fetch` uses `time.sleep` (which releases the GIL) and `async_fetch` uses `await asyncio.sleep`. They stand in for a network call.
- In step 1, `procs.submit(cpu_task, 1).result()` warms up the worker processes so startup time isn't counted in the measurement.
- `rate_limited()` tracks `in_flight` and `peak` around `async with semaphore:` to prove the cap holds: 8 calls in 3 waves.
- `main(include_processes=True)` takes a flag so tests can skip the process pool. Process pools need importable functions, and test-loaded modules aren't importable by name on platforms that start processes with "spawn" (macOS, Windows).

## Run It

```bash
uv run python modules/01-python-for-developers/07-asyncio-and-concurrency/main.py
```

Output (captured in CI on a 4-core runner; your timings will differ):

```text
  CPU cores                    4
  GIL enabled                  True

[Step 1] CPU-bound: 4 x cpu_task, 4 workers
------------------------------------------------------------------------
  approach    seconds
  ----------  -------
  sequential  0.47
  threads     0.45
  processes   0.20
  Threads don't speed up pure-Python CPU work: one thread holds the GIL at a time.

[Step 2] I/O-bound: 8 tracking lookups, 0.2s each
------------------------------------------------------------------------
  approach    seconds
  ----------  -------
  sequential  1.60
  threads     0.20
  asyncio     0.20
  Waiting on I/O releases the GIL, so threads and asyncio both overlap the waits.

[Step 3] asyncio.gather keeps input order, whatever finishes first
------------------------------------------------------------------------
  results                      ['1Z000000: in transit', '1Z000001: in transit', '1Z000002: in transit']
  elapsed                      0.20 s for 3 calls

[Step 4] TaskGroup: if one task fails, the others are cancelled
------------------------------------------------------------------------
  caught                       ['1Z000101: carrier API unavailable']
  slow task cancelled?         True

[Step 5] Semaphore: cap concurrency (provider rate limits)
------------------------------------------------------------------------
  calls / peak in flight       8 / 3
  elapsed                      0.60 s (ceil(8/3) = 3 waves x 0.2 s)

[Step 6] Timeouts and running blocking code from async
------------------------------------------------------------------------
  asyncio.timeout(0.1)         TimeoutError after 0.1 s
  asyncio.to_thread            1Z000201: in transit
```

## Experiment

1. Replace `await asyncio.sleep(IO_LATENCY_S)` in `async_fetch` with `time.sleep(IO_LATENCY_S)`. What happens to the asyncio timing, and why is this the most common asyncio bug?
2. Increase `TRACKING_IDS` to 1,000 items and compare threads with asyncio. Watch memory as well as time.
3. In step 5, change `limit=3` to `limit=1` and to `limit=8`. Plot elapsed time against limit.
4. Swap `TaskGroup` for `asyncio.gather` in step 4. Is the slow task still cancelled? Try `gather(..., return_exceptions=True)`.

## Exercises

Open `exercises.py`.

1. **Easy:** `fetch_all(ids, fetch)`: concurrent calls, results in input order.
2. **Medium:** `bounded_map(func, items, limit)`: concurrency capped by a semaphore.
3. **Hard:** `first_success(factories, timeout)`: a "hedged request" that starts every call, returns the first success, cancels the rest, and handles all-fail and timeout cases. Production systems use this to race a primary and a fallback LLM provider.

```bash
uv run pytest modules/01-python-for-developers/07-asyncio-and-concurrency --target=exercises
```

## Common Pitfalls

- **Blocking calls in async code.** `time.sleep`, `requests.get`, or a CPU-heavy loop freezes every coroutine. Use async libraries (`httpx2.AsyncClient`, async SDK clients) or `asyncio.to_thread`.
- **Forgetting `await`.** `fetch(x)` without `await` creates a coroutine object that never runs. Python warns "coroutine was never awaited".
- **Unbounded `gather`.** `gather` over 10,000 API calls opens 10,000 connections and triggers rate limits. Use a semaphore.
- **Calling `asyncio.run` inside async code.** There is one loop per thread. Inside async code, `await` instead.
- **Fire-and-forget tasks.** Tasks you don't keep a reference to can be garbage-collected, and their exceptions get lost. Use `TaskGroup`.

## Industry Reality Check

- **Established:** asyncio for I/O-bound services, and async clients in every major LLM SDK (`AsyncOpenAI`, `AsyncAnthropic`, Ollama's `AsyncClient`). FastAPI and most agent frameworks are async-first.
- **Emerging:** free-threaded Python (no GIL). It promises parallel threads for CPU work, but library support is still catching up. Expect it to matter more over the next few years.
- **Likely hype:** "async makes everything faster." It only helps when you wait on many things at once. A single LLM call takes just as long with `await`.

## Key Takeaways

- The GIL lets one thread run Python bytecode at a time. Threads help with I/O, not with pure-Python CPU work.
- Use processes for CPU-bound Python work and asyncio (or threads) for I/O-bound work.
- `gather` keeps result order. `TaskGroup` adds cancel-on-failure and grouped errors.
- Cap concurrency with a `Semaphore` and bound waits with `asyncio.timeout`.
- Never block the event loop. Push blocking calls to `asyncio.to_thread`.

## Go Deeper

- 🛠 **asyncio: Coroutines and Tasks**, Python documentation (Intermediate). `gather`, `TaskGroup`, timeouts, cancellation, with examples. [docs.python.org](https://docs.python.org/3.12/library/asyncio-task.html)
- 🛠 **concurrent.futures**, Python documentation (Intermediate). Thread and process pools with the same interface. [docs.python.org](https://docs.python.org/3.12/library/concurrent.futures.html)
- 🛠 **Python support for free threading**, Python HOWTO (Advanced). What the free-threaded build changes, and how to check if a build has the GIL. [docs.python.org](https://docs.python.org/3/howto/free-threading-python.html)
- 📄 **PEP 703: Making the Global Interpreter Lock Optional in CPython** (Advanced). Why the GIL exists and the plan to make it optional. [peps.python.org](https://peps.python.org/pep-0703/)

## Next

[01.08 — Testing with pytest](../08-testing-with-pytest/README.md)
