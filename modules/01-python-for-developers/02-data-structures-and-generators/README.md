# 01.02 — Data Structures, Comprehensions, Iterators, and Generators
> Prerequisites: [01.01](../01-pythons-mental-model/README.md) | Time: 1 h | Requires: local
> Library versions: Python 3.12 standard library only (`csv`, `collections`, `itertools`, `tracemalloc`)

## Learning Objectives

You will be able to:

1. Choose between `list`, `tuple`, `dict`, and `set` by their access patterns and costs.
2. Write list, dict, and set comprehensions and generator expressions.
3. Use `Counter`, `defaultdict`, and `deque` for counting, grouping, and bounded buffers.
4. Explain the iterator protocol and write a generator pipeline that streams a file.
5. Measure the memory difference between materializing data and streaming it.

## Connecting to What You Know

- `list` is a dynamic array: O(1) indexed access and append, O(n) insert at the front.
- `dict` is a hash map that keeps insertion order. Lookups are O(1) on average.
- `set` is a hash set, the fastest way to test membership.
- `tuple` is an immutable sequence, used for fixed records and as dict keys.
- An **iterator** is a cursor: call `next()` until it signals that it's exhausted. A
  **generator** is a function that produces an iterator lazily, the same idea as a lazy stream
  or a database cursor that fetches rows on demand.

## The Big Idea (Plain English)

A list is a printed report. Every row exists on paper at the same time, so you need a desk big
enough to lay it all out, but you can flip straight to row 312 or read it twice. A generator is
a colleague who reads the rows to you aloud, one at a time, only when you say "next". They need
no desk at all, just the one row they are reading. If you only want the first three rows that
mention a refund, you stop them after the third one, and the rest of the report is never read.

The analogy extends to pipelines. Put three colleagues in a row: the first reads raw rows from
the file, the second listens and only repeats the urgent ones, and the third listens to the
second and repeats only the subject line. You ask the third for "next". They ask the second, who
asks the first as many times as it takes to find an urgent row. Work happens only when you
ask, and only as much as your request needs. That is a **lazy** pipeline, and it is how this
course will later stream thousands of documents into an embedding model without running out of
memory.

The analogy breaks down in two places. A colleague can read the report again from the top if
you ask, but a generator cannot: once it has read a row aloud, that row is gone, and a second
pass gives you nothing. And a human reader notices a missing file before you even ask; a
generator does not check anything until the first "next".

## Where You've Seen This

LLM applications move a lot of text through pipelines. A support-ticket export, a folder of
PDFs, or a website crawl gets loaded, cleaned, split into chunks, and sent to an embedding API
in batches. Streaming each stage with generators keeps memory flat whether you process 500
documents or 5 million. `itertools.batched` produces the fixed-size batches that embedding and
LLM APIs expect.

## How It Actually Works

### The problem: the wrong container, or all the data at once

Two mistakes dominate data code in GenAI projects. The first is choosing a container by habit.
Checking `if ticket_id in seen_ids` inside a loop, where `seen_ids` is a list of 500,000 IDs,
compares against every item on every check: 500,000 lookups can mean on the order of 10¹¹
comparisons. Changing one line to a set makes each lookup a single hash computation.

The second is loading everything before doing anything. `rows = list(read_all_documents())`
holds every document in memory at once. On the 500 tickets in this lesson that costs a few
hundred KiB, as measured below. On a 5-million-document crawl it costs gigabytes and the process
gets killed by the operating system, usually after hours of work. Both mistakes have the same
fix: know what each container and each iteration style costs.

### Containers and their costs

| Type | Literal | Ordered | Mutable | Lookup | Typical use |
|---|---|---|---|---|---|
| `list` | `[1, 2]` | yes | yes | by index O(1), by value O(n) | sequences you append to |
| `tuple` | `(1, 2)` | yes | no | by index O(1) | fixed records, dict keys |
| `dict` | `{"a": 1}` | insertion order | yes | by key O(1) average | records, indexes, caches |
| `set` | `{1, 2}` | no | yes | membership O(1) average | dedup, membership tests |

**O(1)** means the cost does not grow with the number of items n. **O(n)** means it grows in
proportion to n. "Average" means a typical operation; an unlucky one can cost more.

Keys of dicts and members of sets must be **hashable**, which means immutable in practice:
strings, numbers, and tuples of hashables. Lists can't be dict keys.

### How a list works: a dynamic array

A `list` stores references (one machine word each, 8 bytes on a 64-bit system) in one
contiguous block of memory, so `lst[i]` is a single address calculation: O(1). When the block is
full, `append` allocates a bigger block, copies the references over, and frees the old block.
To keep this rare, the list **over-allocates**: it reserves more slots than it needs.

Worked example, measured with `sys.getsizeof` on Python 3.12 while appending 20 items to an
empty list:

| Appending item number | Capacity after | Reallocation? |
|---|---|---|
| 1 | 4 | yes |
| 2, 3, 4 | 4 | no |
| 5 | 8 | yes |
| 6 to 8 | 8 | no |
| 9 | 16 | yes |
| 10 to 16 | 16 | no |
| 17 | 24 | yes |
| 18 to 20 | 24 | no |

Twenty appends cause four reallocations. Because capacity grows in proportion to the current
size, the copying cost averaged over all appends stays constant: **amortized O(1)**. Inserting
at the front is different. `lst.insert(0, x)` must shift every existing reference one slot to
the right, so it is O(n). If you need fast operations at both ends, use `collections.deque`.

### How a dict and a set work: hash tables

A **hash function** turns a key into an integer, its **hash**, always the same integer for equal
keys. `hash(5)` is 5, `hash(13)` is 13. A dict keeps an array of slots whose size is a power of
two, and uses the low bits of the hash as the starting slot: `hash(key) % size`. If that slot is
taken by a different key (a **collision**), it probes other slots in a fixed pseudo-random order
until it finds the key or an empty slot.

Worked example: a dict with 8 slots (the smallest size CPython uses), inserting keys 5 and 13.

| Key | hash | Start slot `hash % 8` | Outcome |
|---|---|---|---|
| 5 | 5 | 5 | empty, store at slot 5 |
| 13 | 13 | 5 | taken by 5: collision |

For the next probe CPython computes `perturb = hash >> 5` (13 shifted right by 5 bits is 0) and
then `slot = (5 × slot + perturb + 1) % 8 = (25 + 0 + 1) % 8 = 26 % 8 = 2`. Slot 2 is empty, so
13 goes there. A lookup of 13 later repeats exactly the same steps and finds it on the second
probe. Mixing in higher bits of the hash (`perturb`) on later probes spreads out keys whose low
bits agree.

To keep probe sequences short, CPython never lets the table get more than about two-thirds full.
An 8-slot dict holds at most 5 keys; inserting the sixth key allocates a 16-slot table (which
holds 10) and re-inserts everything. Measured with `sys.getsizeof`, the dict's size jumps exactly
at the 6th and the 11th insertion. Because most slots are short probe sequences away from their
start, an average lookup takes a small constant number of steps, which is where "O(1) average"
comes from.

This explains three rules you already met:

- **Keys must be hashable.** If a list were a key and you appended to it, its hash would change,
  and the dict would look in the wrong slot forever. So mutable built-ins refuse to be hashed:
  `{["a"]: 1}` raises `TypeError`.
- **Insertion order is kept.** Since Python 3.7, a dict stores entries in a separate compact
  array in insertion order; the slot table holds indexes into it. Iteration walks the compact
  array.
- **Sets have no order you can rely on.** A set is a hash table of keys only, and iterates in
  slot order. String hashes are **randomized** per process (a defense against attackers who
  craft colliding keys), so the order of a set of strings can change between runs. That is why
  `main.py` prints `sorted(channels)`.

### Comprehensions

```python
[t["ticket_id"] for t in rows if t["priority"] == "urgent"]  # list
{t["channel"] for t in rows}  # set
{t["ticket_id"]: int(t["first_response_minutes"]) for t in rows}  # dict
(t["subject"] for t in rows)  # generator expression (lazy)
```

Read them left to right as "expression, for each item, if condition". If a comprehension
needs more than one `for` and one `if`, write a normal loop instead.

A comprehension runs in its own small scope, so its loop variable does not leak out and
overwrite a variable of the same name. The first three forms build the whole container
immediately. The fourth, with round brackets, builds nothing yet: it returns a generator that
produces one item per `next()`.

### The iterator protocol

Two terms first. An **iterable** is any object you can loop over: it has an `__iter__` method
that returns an iterator. An **iterator** is the cursor itself: it has `__next__`, which
returns the next item or raises `StopIteration` when there are none left, and an `__iter__` that
returns itself. A list is iterable but is not an iterator; each `iter(my_list)` gives you a
fresh, independent cursor. A file object and a generator are their own iterators, so there is
only ever one cursor.

```mermaid
sequenceDiagram
    participant L as for loop
    participant I as iterable (list, file, generator)
    participant It as iterator
    L->>I: iter(iterable)
    I-->>L: iterator
    loop until StopIteration
        L->>It: next(iterator)
        It-->>L: item
    end
    It-->>L: raise StopIteration
```

*What to notice:* `for` loops, comprehensions, `list()`, `sum()`, and unpacking all use these
two calls. Any object with `__iter__` and `__next__` works everywhere.

A `for` loop is shorthand for this:

```python
iterator = iter(rows)
while True:
    try:
        t = next(iterator)
    except StopIteration:
        break
    ...  # loop body
```

Worked example: `list(Countdown(3))` from `main.py`, by hand. `__iter__` returns the object
itself, then `list` calls `__next__` until it raises:

| Call | `self.current` before | Check `current <= 0` | `current` after | Returns |
|---|---|---|---|---|
| 1st `next` | 3 | False | 2 | 2 + 1 = 3 |
| 2nd `next` | 2 | False | 1 | 2 |
| 3rd `next` | 1 | False | 0 | 1 |
| 4th `next` | 0 | True | 0 | raises `StopIteration` |

So the result is `[3, 2, 1]`. `next(it, "done")` in Step 4 shows the two-argument form: instead
of raising `StopIteration` when exhausted, it returns the default.

### Generators

A function containing `yield` returns a generator when called; its body doesn't run yet. Each
`next()` runs the body until the next `yield`, then pauses with all local variables intact.
`yield from inner` delegates to another iterable. In `read_tickets`, the `with open(...)`
block stays open while rows are being consumed and closes when the generator finishes.

Python implements the pause by keeping the function's **frame** (its local variables and the
position of the next instruction) alive inside the generator object instead of discarding it at
return. Worked example: trace this generator, line by line.

```python
def gen():
    print("body starts")
    yield 1
    print("resumed after 1")
    yield 2
    print("resumed after 2, returning")
```

| You run | Body executes | Printed | Result |
|---|---|---|---|
| `g = gen()` | nothing | | a generator object, paused before line 1 |
| `next(g)` | up to `yield 1` | `body starts` | `1`; paused at `yield 1` |
| `next(g)` | from after `yield 1` to `yield 2` | `resumed after 1` | `2`; paused at `yield 2` |
| `next(g)` | from after `yield 2` to the end | `resumed after 2, returning` | raises `StopIteration` |
| `next(g)` again | nothing | | raises `StopIteration` again |

Generators can be consumed **once**. Calling `list(gen)` a second time returns `[]`. If you
need two passes, call the generator function again, or materialize the data once with `list()`.

### A lazy pipeline, traced

Step 5 chains three lazy stages and pulls from the end:

```mermaid
flowchart LR
    F[read_tickets: one CSV row per next] --> O[only: keep defect + urgent]
    O --> S[generator expression: take subject]
    S --> I[islice: stop after 3]
    I --> R[list: the 3 results]
```

*What to notice:* data flows left to right, but requests flow right to left; `list` asks
`islice`, which asks the stage before it, and so on, one item at a time.

Worked example with five hypothetical rows and `islice(..., 2)`:

| Row | category, priority | `only` keeps it? | Subjects produced so far |
|---|---|---|---|
| R1 | product_defect, urgent | yes | 1 |
| R2 | shipping, low | no | 1 |
| R3 | product_defect, high | no | 1 |
| R4 | product_defect, urgent | yes | 2: `islice` stops |
| R5 | product_defect, urgent | never read | |

Four rows were read from disk and one never was. At no point were more than one row and two
subjects in memory. In the real run, `islice(subjects, 3)` stops at the third urgent defect, and
the rest of the 500-row file is never parsed.

### Batching

`itertools.batched(iterable, n)` (new in 3.12) groups a stream into tuples of up to n items. It
is lazy, like the other stages. For 500 tickets and n = 64: 500 = 7 × 64 + 52, so you get seven
full batches and one batch of 52, matching the output `[64, 64, 64, 64, 64, 64, 64, 52]`.
Embedding and LLM APIs accept a limited number of inputs per request, so later modules send
`batched(chunks, 64)` one request per batch.

### Memory, measured

`tracemalloc` records memory allocated by Python code. Step 7 sums the body lengths of 500
tickets two ways. The run below needed about 552 KiB at peak with `list(...)` and about 40 KiB
streaming, roughly 14 times less. With a million rows, the list version needs gigabytes while
the streaming version stays flat.

Where the numbers come from: the list version holds all 500 row dicts (each with its keys and
string values) at the same moment, about 552 ÷ 500 ≈ 1.1 KiB per ticket. The generator version
holds one row dict plus the `csv` reader's read buffer, and each row becomes garbage as soon as
`sum` has taken its length. As a rough extrapolation from these numbers, a million tickets of
the same shape would need about 1,000,000 × 1.1 KiB ≈ 1 GiB as a list, and still roughly one
row's worth of memory when streamed.

### `collections` and `itertools`

- `Counter(iterable)` counts hashable items. `.most_common(n)` sorts by count.
- `defaultdict(list)` creates a missing key's value on first access, which makes grouping a one-liner.
- `deque(maxlen=n)` is a double-ended queue that discards the oldest items. Use it for sliding windows and "last N" buffers.
- `itertools.islice(it, n)` takes the first n items of any iterator, lazily.
- `itertools.batched(it, n)` (new in 3.12) yields tuples of up to n items.

`Counter` is a dict subclass whose missing keys read as 0, so counting is `c[key] += 1` with no
existence check. `defaultdict(list)` stores a **factory** (here the `list` class itself, called
with no arguments) and calls it the first time a missing key is read. A `deque` is a linked
sequence of fixed-size blocks, so adding or removing at either end is O(1). With `maxlen=3`,
appending a fourth item drops the oldest, which is how Step 3 ends with
`['T-10498', 'T-10499', 'T-10500']`.

### Why it is designed this way

- **A pull model instead of callbacks.** A push design (the producer calls your function for
  every item) cannot easily stop early and makes chaining awkward. With iterators, the consumer
  decides when to ask, so `islice` can stop a pipeline and nothing upstream does extra work.
- **Generators instead of hand-written iterator classes.** `Countdown` needs a class, an
  attribute for state, and a manual `StopIteration`. A generator gets the same behavior from a
  normal-looking function, because the paused frame stores the state for you.
- **Single-use instead of rewindable.** Rewinding would require buffering everything already
  produced, which is exactly the memory cost laziness avoids. If you need two passes, you
  choose to pay for it with `list(...)`.

### Variants you will meet later

- **Async generators** (`async def` with `yield`, 01.07) stream LLM output token by token in
  Module 04, consumed with `async for`.
- **Overlapping windows** over text are the basis of chunking in Module 06; Exercise 3 builds the
  generator with a `deque(maxlen=size)`.
- **DataFrames** (01.10) store columns as packed arrays instead of row dicts, which is far more
  compact for numeric data.

### Failure modes and limits

- **Errors appear late.** Because a generator's body does not run until the first `next()`,
  `read_tickets()` with a missing file does not raise when you call it; it raises `SetupError`
  when something first pulls a row, which may be far away in the code.
- **A half-consumed generator keeps resources open.** If you stop reading from `read_tickets`
  early, the file stays open until the generator is closed or garbage-collected. Call `.close()`
  or exhaust it when that matters.
- **Laziness can't help with operations that need everything.** Sorting, a median, or
  deduplicating across the whole stream must see every item; memory then grows with the data.
- **Hash tables cost memory.** A dict or set uses several times the memory of a list of the same
  items, because of empty slots. For millions of small items, that matters.

### Check your understanding

1. You call `gen = read_tickets()` and then `len(list(gen))` twice. What are the two results?

   <details><summary>Answer</summary>

   500, then 0. The first `list` exhausts the generator; the second gets an iterator that
   immediately raises `StopIteration`.

   </details>

2. In the 8-slot hash table example, where would key 21 go, given that 5 is in slot 5 and 13 in slot 2?

   <details><summary>Answer</summary>

   21 % 8 = 5, which is taken. `perturb` is 21 >> 5 = 0, so the next probe is
   (5 × 5 + 0 + 1) % 8 = 2, which is taken by 13. The probe after that is
   (5 × 2 + 0 + 1) % 8 = 11 % 8 = 3, which is empty, so 21 goes to slot 3.

   </details>

3. How many batches does `itertools.batched(range(130), 64)` produce, and what are their sizes?

   <details><summary>Answer</summary>

   Three: 130 = 2 × 64 + 2, so sizes 64, 64, and 2.

   </details>

4. Why can't you use a list as a dict key, but you can use a tuple of strings?

   <details><summary>Answer</summary>

   A dict finds a key by its hash. If the key could change after insertion, its hash would
   change and the dict would look in the wrong slot. Lists are mutable and refuse to be hashed;
   a tuple of strings is immutable, so its hash is stable.

   </details>

5. In the five-row pipeline example, how many rows would be read with `islice(..., 3)`?

   <details><summary>Answer</summary>

   All five. Only R1, R4, and R5 match, so the third subject appears at R5. If the file had more
   rows, row 6 would not be read.

   </details>

## Code Walkthrough

- `read_tickets()` is a generator over `csv.DictReader`, which yields each row as a `dict[str, str]`. CSV values are always strings, so convert them with `int(...)` where needed.
- `only(tickets, **wanted)` returns a generator expression, so filtering stays lazy.
- `ticket_id, created_at, *rest = first.values()` is extended unpacking: the first two values get names and the rest are collected into a list.
- `Countdown` implements `__iter__` and `__next__` by hand, which is exactly what a generator gives you for free.
- In step 5 the pipeline `only(...)` → generator expression → `islice(..., 3)` reads only as many rows as it needs to find three matches.

## Run It

```bash
uv run python modules/01-python-for-developers/02-data-structures-and-generators/main.py
```

Output (captured in CI; trimmed):

```text
[Step 2] Comprehensions: build containers declaratively
------------------------------------------------------------------------
  urgent tickets (list)        36, first 3: ['T-10023', 'T-10049', 'T-10070']
  channels (set)               ['chat', 'email', 'phone', 'web_form']
  minutes_by_id['T-10002']     623

[Step 3] collections: Counter, defaultdict, deque
------------------------------------------------------------------------
  category        tickets
  --------------  -------
  shipping        147
  returns         105
  product_defect  83
  billing         61
  sizing          55
  account         49
  priorities seen              {'high': 103, 'low': 184, 'medium': 177, 'urgent': 36}
  last 3 tickets (deque)       ['T-10498', 'T-10499', 'T-10500']
...
[Step 5] A lazy generator pipeline
------------------------------------------------------------------------
  first 3 urgent defect subjects ['Safety issue with Cascade Water Filter', 'Safety issue with Ember Camp Stove', 'Warranty claim']

[Step 6] Batching for later lessons (embedding and API calls go in batches)
------------------------------------------------------------------------
  itertools.batched(rows, 64) sizes [64, 64, 64, 64, 64, 64, 64, 52]

[Step 7] Memory: materialize a list vs. stream with a generator
------------------------------------------------------------------------
  peak with list(...)          552 KiB
  peak with generator          40 KiB
  ratio                        14x less memory when streaming
```

The data is `data/support_tickets.csv`: 500 synthetic tickets generated by
`scripts/build_support_tickets.py` with a fixed seed, so your counts match these.

## Experiment

1. Call `gen = read_tickets()`, then `len(list(gen))` twice. Explain the second result.
2. Change the batch size in step 6 to 100. Then pass a generator that yields 1,000,000 synthetic dicts and check that memory stays flat.
3. Time `"T-10499" in ids_list` against `"T-10499" in ids_set` using `timeit` for 500 IDs, then 500,000 IDs.
4. Replace `Counter` in step 3 with a plain dict and `dict.get(key, 0) + 1`. Which version reads better?

## Exercises

Open `exercises.py`.

1. **Easy:** `top_categories(tickets, n)`: the most common categories, with ties broken alphabetically.
2. **Medium:** `median_minutes_by(tickets, field)`: group, then compute the median per group.
3. **Hard:** `sliding_windows(items, size, step)`: a lazy generator of overlapping windows that works on infinite input. Module 06 uses this idea for overlapping text chunks.

```bash
uv run pytest modules/01-python-for-developers/02-data-structures-and-generators --target=exercises
```

## Common Pitfalls

- **Consuming a generator twice.** The second pass is silently empty.
- **Expecting a generator to fail early.** Calling `read_tickets()` on a missing file raises nothing; the error appears at the first `next()`, possibly far from the call.
- **Relying on set order.** String hashes are randomized per process, so a set of strings can iterate in a different order on every run. Sort before printing or comparing.
- **Modifying a list or dict while iterating over it.** You get skipped items or `RuntimeError`. Iterate over a copy (`list(d)`) or build a new container.
- **Using a list for membership tests in a loop.** `x in big_list` is O(n). Convert to a set once.
- **Unhashable keys.** `{["a"]: 1}` raises `TypeError`. Use a tuple.
- **Forgetting CSV values are strings.** `"90" > "120"` is `True`, because strings compare character by character.

## Industry Reality Check

- **Established:** generator pipelines and batching are how data is prepared for embeddings and fine-tuning everywhere. The standard library tools here are the base that frameworks build on.
- **Emerging:** columnar, lazy dataframe engines for large text corpora. These are covered lightly in 01.10.
- **Likely hype:** "you need a big-data cluster to prepare data for LLM apps." Most RAG corpora at companies fit on one machine and stream fine with the tools in this lesson.

## Key Takeaways

- Pick containers by access pattern: list for order, dict for lookup by key, set for membership, tuple for fixed records.
- Comprehensions build containers in one expression. Generator expressions do the same lazily.
- The iterator protocol (`iter`, `next`, `StopIteration`) powers every `for` loop.
- Generators stream data with flat memory, can be chained into pipelines, and can be consumed only once.
- `Counter`, `defaultdict`, `deque`, `islice`, and `batched` cover most data-wrangling tasks.

## Go Deeper

- 🛠 **Data Structures**, Python Tutorial (Beginner). Official walkthrough of lists, tuples, sets, dicts, and comprehensions. [docs.python.org](https://docs.python.org/3.12/tutorial/datastructures.html)
- 🛠 **itertools**, Python documentation (Intermediate). The full toolbox for lazy iteration, with recipes worth copying. [docs.python.org](https://docs.python.org/3.12/library/itertools.html)
- 🛠 **Functional Programming HOWTO: Iterators and Generators**, Python documentation (Intermediate). How iterators, generators, and generator expressions work. [docs.python.org](https://docs.python.org/3.12/howto/functional.html)
- 🛠 **TimeComplexity**, Python Wiki (Intermediate). Big-O costs of operations on the built-in containers. [wiki.python.org](https://wiki.python.org/moin/TimeComplexity)

## Next

[01.03 — Functions, Closures, Decorators, and Context Managers](../03-functions-decorators-context-managers/README.md)
