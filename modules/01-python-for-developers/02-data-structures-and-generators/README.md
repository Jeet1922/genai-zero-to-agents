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

A list is a printed report: every row exists on paper at once. A generator is a person reading
the rows aloud one at a time. They don't need a desk big enough for the whole report, and if
you only want the first three rows you can stop them after three.

## Where You've Seen This

LLM applications move a lot of text through pipelines. A support-ticket export, a folder of
PDFs, or a website crawl gets loaded, cleaned, split into chunks, and sent to an embedding API
in batches. Streaming each stage with generators keeps memory flat whether you process 500
documents or 5 million. `itertools.batched` produces the fixed-size batches that embedding and
LLM APIs expect.

## How It Actually Works

### Containers and their costs

| Type | Literal | Ordered | Mutable | Lookup | Typical use |
|---|---|---|---|---|---|
| `list` | `[1, 2]` | yes | yes | by index O(1), by value O(n) | sequences you append to |
| `tuple` | `(1, 2)` | yes | no | by index O(1) | fixed records, dict keys |
| `dict` | `{"a": 1}` | insertion order | yes | by key O(1) average | records, indexes, caches |
| `set` | `{1, 2}` | no | yes | membership O(1) average | dedup, membership tests |

Keys of dicts and members of sets must be **hashable**, which means immutable in practice:
strings, numbers, and tuples of hashables. Lists can't be dict keys.

### Comprehensions

```python
[t["ticket_id"] for t in rows if t["priority"] == "urgent"]  # list
{t["channel"] for t in rows}  # set
{t["ticket_id"]: int(t["first_response_minutes"]) for t in rows}  # dict
(t["subject"] for t in rows)  # generator expression (lazy)
```

Read them left to right as "expression, for each item, if condition". If a comprehension
needs more than one `for` and one `if`, write a normal loop instead.

### The iterator protocol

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

### Generators

A function containing `yield` returns a generator when called; its body doesn't run yet. Each
`next()` runs the body until the next `yield`, then pauses with all local variables intact.
`yield from inner` delegates to another iterable. In `read_tickets`, the `with open(...)`
block stays open while rows are being consumed and closes when the generator finishes.

Generators can be consumed **once**. Calling `list(gen)` a second time returns `[]`. If you
need two passes, call the generator function again, or materialize the data once with `list()`.

### Memory, measured

`tracemalloc` records memory allocated by Python code. Step 7 sums the body lengths of 500
tickets two ways. The run below needed about 552 KiB at peak with `list(...)` and about 40 KiB
streaming, roughly 14 times less. With a million rows, the list version needs gigabytes while
the streaming version stays flat.

### `collections` and `itertools`

- `Counter(iterable)` counts hashable items. `.most_common(n)` sorts by count.
- `defaultdict(list)` creates a missing key's value on first access, which makes grouping a one-liner.
- `deque(maxlen=n)` is a double-ended queue that discards the oldest items. Use it for sliding windows and "last N" buffers.
- `itertools.islice(it, n)` takes the first n items of any iterator, lazily.
- `itertools.batched(it, n)` (new in 3.12) yields tuples of up to n items.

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
