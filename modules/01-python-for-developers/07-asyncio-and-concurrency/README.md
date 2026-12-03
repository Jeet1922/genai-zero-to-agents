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

Picture one chef and eight pots of soup. Each pot needs a few seconds of attention (add stock,
stir, set a timer) and then twenty minutes of simmering. A sensible chef doesn't stand in front of
pot one for twenty minutes. They start pot one, set its timer, start pot two, and so on. When a
timer rings, they go back to that pot for a few seconds, then return to whatever else is ready.
One person finishes eight soups in about the time of one, because the slow part, the simmering,
overlaps. That chef is the **event loop**, each pot is a **coroutine**, and "set a timer and walk
away" is `await`. The board of timers the chef glances at is how the loop knows which pot needs
attention next.

Now suppose each dish instead needs twenty minutes of chopping. Waiting doesn't help, because the
chef's hands are busy the whole time. Hiring more cooks for the same kitchen doesn't help much
either, if the kitchen has a single knife: only the cook holding the knife can chop, and they pass
it around every few moments. That single knife is the **global interpreter lock (GIL)**, and the
cooks are threads. Cooks who are waiting for an oven put the knife down, so for simmering-style
work threads do overlap well. For chopping-style work you need separate kitchens, each with its
own knife: processes. The cost is that ingredients must be packed up and carried between kitchens.

The analogy breaks down in two places. First, a real chef notices a pot boiling over and drops
everything. The event loop cannot interrupt a coroutine: a coroutine that starts "chopping" (a long
calculation or a blocking call) keeps the loop's only pair of hands until it reaches an `await`,
and every other pot waits. Second, some kitchen tools work without the knife: libraries such as
NumPy run their heavy loops in compiled code that releases the GIL, so threads *can* run those in
parallel even though pure-Python code cannot.

## Where You've Seen This

LLM applications are dominated by waiting. A model call takes 0.5–30 seconds; an embedding
call, a vector search, or a tool call takes 50–500 ms. A RAG pipeline that rewrites a query
three ways (06.05) or an agent that calls four tools at once (07.03) should run those calls
concurrently. Providers enforce rate limits, so you also need to cap how many calls are in
flight. FastAPI (01.09, Module 14) serves many users at once using asyncio.

## How It Actually Works

### The problem

Step 2 of `main.py` looks up eight tracking IDs. Each lookup spends 0.2 s waiting for a (simulated)
carrier API. Done one after another, that is 8 × 0.2 = 1.6 s, and the "Run It" output shows
`sequential 1.60`. Almost all of that time the program does nothing: it waits for a reply. An agent
that calls four tools, or a RAG pipeline that sends three query rewrites to a model, has the same
shape, with waits of seconds rather than fractions of a second. Users feel every one of them.

The obvious fix, "use more threads", works for waiting but not for computing. Step 1 runs a
pure-Python arithmetic loop four times. Four threads took 0.45 s against 0.47 s sequentially:
essentially no gain on a 4-core machine. To pick the right tool you need to know *why* threads
help in one case and not the other, and what asyncio does differently.

### Intuition, built step by step

**Step 1: classify the work.** Work is **I/O-bound** when most of its time is spent waiting for
something outside the CPU: a network reply, a disk read, a database. It is **CPU-bound** when most
of its time is spent computing. LLM API calls, embeddings over HTTP, vector-database queries, and
tool calls are I/O-bound. Tokenizing a large corpus in pure Python is CPU-bound.

**Step 2: threads let the OS switch between tasks.** A **thread** is a sequence of execution that
the operating system schedules. The OS can pause any thread at any moment and run another. That is
**preemptive multitasking**: the scheduler decides when to switch, not your code.

**Step 3: Python adds a lock around its interpreter.** In standard CPython, a thread must hold the
GIL to execute Python bytecode. So even with four threads on four cores, only one runs Python code
at any instant. Threads that are blocked in I/O (a socket read, `time.sleep`) release the GIL
while they wait. So threads overlap waits but not Python computation.

**Step 4: a function that can pause.** An `async def` function, when called, does not run. It
returns a **coroutine object**: a paused function with its own local variables and a position. Each
time something resumes it, it runs until the next `await` of something not yet ready, then pauses
again and hands control back.

**Step 5: one loop drives many paused functions.** The event loop keeps a queue of coroutines that
are ready to continue and a list of timers and sockets they are waiting on. It runs one ready
coroutine until it pauses, then the next. When nothing is ready, it asks the OS to wake it when any
socket has data or the next timer is due. One thread, no GIL contention, and thousands of waits can
overlap.

**Step 6: switching only happens at `await`.** Unlike threads, a coroutine is never paused between
two ordinary lines of code. That is **cooperative multitasking**: each coroutine decides when to
give up control. It makes reasoning about shared state easier, and it makes one long-running or
blocking line dangerous, because nothing else runs until it finishes.

### Precise definitions

- **Concurrency** means several tasks are in progress during the same period, possibly by taking
  turns. **Parallelism** means several tasks are executing at the same instant on different cores.
  asyncio gives concurrency; processes give parallelism.
- A **process** is a running program with its own memory. Each Python process has its own
  interpreter and its own GIL. Sending data between processes requires **pickling**: serializing
  Python objects to bytes and back.
- The **GIL** is a mutex inside CPython. The thread holding it executes bytecode. A thread that
  wants it waits for the **switch interval**, which is 0.005 s (5 ms) by default, as reported by
  `sys.getswitchinterval()`. If it still hasn't received the GIL, it sets a flag asking the running
  thread to drop it. The running thread checks that flag between bytecode instructions, releases
  the GIL, and the OS decides which waiting thread gets it next. Blocking I/O calls and many
  compiled libraries release the GIL voluntarily, without waiting for the flag.
- An **awaitable** is anything you can put after `await`: a coroutine, a Task, or a Future.
- A **Task** wraps a coroutine and schedules it on the event loop so it runs without you awaiting
  it directly. `asyncio.create_task`, `gather`, and `TaskGroup.create_task` create Tasks.
- A **Future** is a placeholder for a result that isn't available yet. `await future` pauses until
  someone sets the result.
- The **event loop** repeats this cycle until the main coroutine finishes:

  1. Run every callback in the **ready queue**. Running a Task's callback resumes its coroutine
     until its next pause.
  2. Compute how long until the earliest timer is due.
  3. Ask the OS **selector** (the system call that waits on many sockets at once) to block until a
     socket is ready or that time has passed.
  4. Move every Task whose timer expired or whose socket is ready into the ready queue.

- **Cancellation** asks a Task to stop: the loop raises `asyncio.CancelledError` inside the
  coroutine at the `await` where it is paused. The coroutine can run `finally` blocks and then
  must let the exception propagate. `CancelledError` derives from `BaseException`, so
  `except Exception` does not catch it.
- An **`ExceptionGroup`** carries several exceptions at once. `except* SomeError` handles the
  members of that type.

### Worked example by hand: three coroutines on one loop

Take three coroutines that wait 0.3 s, 0.1 s, and 0.2 s:

```python
async def fetch(name, delay):
    await asyncio.sleep(delay)  # stands in for a network call
    return name


results = await asyncio.gather(fetch("A", 0.3), fetch("B", 0.1), fetch("C", 0.2))
```

The loop's timeline, step by step:

| Time | Loop does | Ready queue after | Timers waiting |
|---|---|---|---|
| 0.0 | `gather` wraps A, B, C in Tasks | A, B, C | none |
| 0.0 | runs A until `await sleep(0.3)` | B, C | A at 0.3 |
| 0.0 | runs B until `await sleep(0.1)` | C | B at 0.1, A at 0.3 |
| 0.0 | runs C until `await sleep(0.2)` | empty | B at 0.1, C at 0.2, A at 0.3 |
| 0.0–0.1 | nothing ready: the selector blocks for 0.1 s | | |
| 0.1 | B's timer fires; B resumes, returns `"B"`; gather stores it in slot 2 | empty | C at 0.2, A at 0.3 |
| 0.2 | C resumes, returns `"C"`; slot 3 | empty | A at 0.3 |
| 0.3 | A resumes, returns `"A"`; slot 1; all slots full, so gather returns | | |

Two facts come out of the table. The total time is 0.3 s, the *longest* wait, not the 0.6 s sum.
And `results` is `["A", "B", "C"]`, the argument order, although the completion order was B, C, A.
Step 3 of `main.py` shows the same thing with three 0.2 s calls: `0.20 s for 3 calls`, results in
input order.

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

### Worked example by hand: a semaphore in waves

Step 5 runs 8 calls of 0.2 s each with `Semaphore(3)`. A **semaphore** is a counter: `async with
semaphore` decrements it if it is above zero, and otherwise pauses until another holder leaves the
block and increments it.

| Time | Counter before | Calls that enter | Calls waiting |
|---|---|---|---|
| 0.0 | 3 | calls 1, 2, 3 (counter reaches 0) | 4–8 |
| 0.2 | calls 1–3 leave, counter back to 3 | calls 4, 5, 6 | 7, 8 |
| 0.4 | calls 4–6 leave | calls 7, 8 | none |
| 0.6 | calls 7, 8 leave | | |

Three waves of 0.2 s: ⌈8 / 3⌉ = 3, and 3 × 0.2 = 0.6 s. The output shows `calls / peak in flight
8 / 3` and `elapsed 0.60 s`. The `in_flight += 1` and `in_flight -= 1` lines in `rate_limited()`
need no lock: there is no `await` between reading and writing the counter, so no other coroutine
can run in between.

### Worked example by hand: TaskGroup cancellation and timeouts

In step 4 a TaskGroup starts `async_fetch("1Z000100")` (0.2 s) and `failing("1Z000101")`
(fails after 0.05 s):

1. t = 0.00: both tasks start and pause at their `sleep`.
2. t = 0.05: `failing` resumes and raises `ConnectionError`.
3. The TaskGroup sees a failed child and cancels the others: the loop raises `CancelledError`
   inside the slow task at its paused `await`.
4. When every child has finished, `async with` raises an `ExceptionGroup` holding the one
   `ConnectionError`. `except* ConnectionError` catches it.

The output shows `caught ['1Z000101: carrier API unavailable']` and `slow task cancelled? True`.

`asyncio.timeout(0.1)` in step 6 uses the same mechanism. At t = 0.1 it cancels the task paused in
the 0.2 s call, and on leaving the block it converts the `CancelledError` into `TimeoutError`.

### Worked example by hand: how the GIL shares one core between threads

Two threads each need 20 ms of pure-Python computation, with the default 5 ms switch interval
(ignoring the small cost of each switch):

| Time (ms) | Holds the GIL | T1 work done | T2 work done |
|---|---|---|---|
| 0–5 | T1 (T2 waits 5 ms, then asks T1 to drop) | 5 | 0 |
| 5–10 | T2 | 5 | 5 |
| 10–15 | T1 | 10 | 5 |
| 15–20 | T2 | 10 | 10 |
| 20–25 | T1 | 15 | 10 |
| 25–30 | T2 | 15 | 15 |
| 30–35 | T1, finishes | 20 | 15 |
| 35–40 | T2, finishes | 20 | 20 |

Both threads finish by 40 ms. Run sequentially, T1 would finish at 20 ms and T2 at 40 ms: the same
total, and T1 is done sooner. Threads bought nothing for this work, which is what step 1 measured
(0.45 s threaded against 0.47 s sequential).

Now make each thread do 1 ms of Python work and then wait 200 ms on a socket. T1 runs 0–1 ms,
starts its wait, and releases the GIL. T2 takes it at 1 ms, runs until 2 ms, and starts its own
wait. Both waits overlap, so both finish at about 202 ms instead of about 402 ms sequentially.
Step 2's `threads 0.20` against `sequential 1.60` is this effect with eight threads.

Processes avoid the GIL entirely: four processes each have their own. Step 1's 0.47 s / 0.20 s is
about a 2.35× speedup on 4 cores, not 4×, because the timed run still includes sending work to the
workers, pickling results back, and scheduling them.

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

### The tools

- `asyncio.run(main())` starts the loop. Call it once, at the top of the program.
- `await asyncio.gather(*coros)` runs coroutines concurrently and returns results **in argument order**. By default the first exception propagates and the other tasks keep running.
- `async with asyncio.TaskGroup() as tg:` (3.11+) is structured concurrency: if one task fails, the others are cancelled, and every failure is raised together as an `ExceptionGroup`, handled with `except*`.
- `asyncio.Semaphore(n)` allows at most `n` holders. Wrap each call in `async with semaphore:` to cap concurrency.
- `async with asyncio.timeout(seconds):` cancels the block and raises `TimeoutError` when time runs out.
- `await asyncio.to_thread(blocking_fn, *args)` runs a blocking function in a worker thread so the loop stays responsive.

### Why it is designed this way

- **Cooperative over preemptive for I/O.** With threads, the OS can switch between any two
  bytecodes, so shared state needs locks, and missing one causes rare, hard-to-reproduce bugs. With
  asyncio, switches happen only at `await`, so the code between two `await`s runs without
  interruption. A Task is also a small Python object, while each thread reserves its own stack, so
  ten thousand concurrent waits are practical with tasks and expensive with threads.
- **Explicit `await` over hidden switching.** Some systems switch tasks implicitly inside every I/O
  call. That looks simpler, but you cannot see from the code where a switch can happen. Writing
  `await` marks every switch point, at the cost of the `async`/`await` keywords spreading through
  the call chain.
- **Coroutines over callbacks.** The older style passes a "call me when done" function to each I/O
  operation. Error handling and sequencing then live in nested callbacks. Coroutines keep ordinary
  control flow (`try`, `for`, `return`) while the loop handles the waiting.
- **Why the GIL exists.** CPython manages memory with reference counts on every object. One global
  lock keeps those counts correct with very little overhead for single-threaded code, and makes
  compiled extensions simpler to write. Earlier attempts to replace it with many fine-grained locks
  slowed single-threaded programs. PEP 703 describes the current, optional free-threaded build.
- **Structured concurrency (`TaskGroup`).** Tasks started inside a block must finish inside it. No
  task outlives its parent, failures are never silently dropped, and cancellation reaches every
  child. `gather` predates this design and keeps its older defaults.

### Variants and related ideas

- **`asyncio.as_completed` and `asyncio.wait`** return results in completion order or let you
  stop at the first completion. Exercise 3 uses `wait(..., return_when=FIRST_COMPLETED)`.
- **`asyncio.Queue`** connects producer and consumer coroutines, the in-process version of a
  message queue.
- **Async iterators and `async for`** consume a stream of values that arrive over time. Module 04
  streams LLM tokens this way.
- **AnyIO and Trio** are alternative async libraries with the same `async`/`await` syntax and a
  stronger focus on structured concurrency. FastAPI runs on AnyIO.
- **`concurrent.futures`** gives thread and process pools one interface; `loop.run_in_executor`
  connects them to asyncio.
- **Free-threaded Python** (3.13+, a separate build) removes the GIL, so threads can run Python
  code in parallel. It isn't the default and library support is still growing.

### Failure modes and limits

- **Blocking the loop.** One `time.sleep(0.2)` or synchronous HTTP call inside a coroutine stops
  every other coroutine for 0.2 s. Symptom: async code that takes as long as sequential code
  (Experiment 1). Python's asyncio debug mode (`PYTHONASYNCIODEBUG=1`) logs callbacks that run
  longer than 0.1 s.
- **Unbounded fan-out.** `gather` over thousands of calls opens thousands of connections and hits
  provider rate limits. Cap it with a semaphore.
- **Races still exist across `await`.** "Check a value, `await` something, then act on the value"
  is not safe, because other coroutines may change it while you were paused.
- **The GIL doesn't make your code thread-safe.** `counter += 1` is several bytecodes, and a
  thread switch can happen between them. Use `threading.Lock` for shared mutable state.
- **Swallowed cancellation.** A bare `except:` or `except BaseException:` that doesn't re-raise
  catches `CancelledError`, and the task keeps running after it was told to stop.
- **Process pool limits.** Arguments and results must be picklable (lambdas and open sockets are
  not), and on macOS and Windows the worker must be able to import the function by name.
  `main(include_processes=True)` exists for that reason.
- **When not to use asyncio:** a single call gains nothing from `await`, and CPU-bound work gains
  nothing from any number of coroutines. Use processes (or a library that releases the GIL) for
  computation.

### Check your understanding

1. `gather` runs three calls that take 0.5 s, 0.2 s, and 0.4 s. About how long does it take, and in
   which order are the results returned?

   <details><summary>Answer</summary>

   About 0.5 s, the longest single wait, because the waits overlap. Results come back in argument
   order (0.5 s call first), not completion order.

   </details>

2. Twelve calls of 0.2 s each run through `Semaphore(5)`. What is the elapsed time and the peak
   number in flight?

   <details><summary>Answer</summary>

   Peak 5. Waves: ⌈12 / 5⌉ = 3 (5, 5, then 2 calls), so about 3 × 0.2 = 0.6 s.

   </details>

3. Why do threads speed up step 2 but not step 1?

   <details><summary>Answer</summary>

   Step 2's threads spend their time in `time.sleep`, which releases the GIL, so the waits overlap.
   Step 1's threads execute pure-Python bytecode the whole time, and the GIL lets only one of them
   do that at a time, so they take turns and finish no sooner than running sequentially.

   </details>

4. A coroutine contains `requests.get(url)` (a blocking HTTP call that takes 1 s). Ten such
   coroutines run under `gather`. How long does it take, and how do you fix it?

   <details><summary>Answer</summary>

   About 10 s. The call never awaits, so each coroutine holds the loop's only thread for the full
   second. Use an async client (`await client.get(url)` with `httpx2.AsyncClient`) or wrap the call
   in `await asyncio.to_thread(...)`.

   </details>

5. In `rate_limited()`, why is `in_flight += 1` safe without a lock, when the same line in threaded
   code would not be?

   <details><summary>Answer</summary>

   Coroutines switch only at `await`, and there is no `await` between reading and writing
   `in_flight`, so no other coroutine can run in between. Threads can be switched between any two
   bytecodes, including in the middle of `+=`.

   </details>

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
- **Assuming the GIL makes threads safe.** It protects the interpreter's internals, not your data. `counter += 1` from two threads can lose updates; use a lock.
- **Catching cancellation by accident.** A bare `except:` around an `await` swallows `CancelledError`, so timeouts and TaskGroup cancellation stop working. Catch `Exception`, or re-raise.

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
