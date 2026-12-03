# 01.10 — NumPy and pandas Essentials
> Prerequisites: [01.09](../09-http-clients-and-fastapi/README.md) | Time: 1 h 15 min | Requires: local
> Library versions: numpy 2.5.5, pandas 3.1.2

## Learning Objectives

You will be able to:

1. Create NumPy arrays and reason about `dtype`, `shape`, and axes.
2. Replace Python loops with vectorized operations and broadcasting, and measure the speedup.
3. Select data with boolean masks, and find the top-k results with `argsort` and `argpartition`.
4. Load, filter, group, pivot, join, and resample tabular data with pandas.
5. Explain why embedding search (Module 05) is just a matrix multiply.

## Connecting to What You Know

- A **NumPy array** is a typed, contiguous block of memory plus a shape: closer to a native array than to a Python list of boxed objects. Operations run in compiled loops over that memory, so `docs @ query` multiplies 5,000 × 384 numbers without the interpreter touching each one.
- A **pandas DataFrame** is an in-memory table with named, typed columns. Think of it as a single SQL table you query with method calls: `df[df.priority == "urgent"]` is `WHERE`, `groupby().agg()` is `GROUP BY`, `merge` is `JOIN`, and `pivot_table` is a cross-tab.

The performance idea is the same one behind batching database writes or sending one bulk API
request instead of a thousand small ones: per-call overhead dominates when each call does very
little work, so you hand over the whole batch and let a fast, specialized engine process it.

## The Big Idea (Plain English)

A Python loop over numbers is a cashier ringing up groceries one item at a time. NumPy is the
conveyor belt and scanner: you hand over the whole cart and it comes back totaled, hundreds of
times faster. pandas is a spreadsheet you drive with commands instead of a mouse.

Walk through why the conveyor belt wins. The slow part at a manual till isn't adding prices. It
is everything around each item: picking it up, finding the barcode, checking whether it is
fruit sold by weight, typing the code. A Python loop has the same overhead per number: the
interpreter looks up what type the value is, finds the right addition routine, and allocates a
new object for the result, every single time. NumPy requires the cart to be packed one way
(every item the same type, lined up in order), and in return it can run one tight, pre-built
routine over the whole row with no per-item checks. pandas puts labels on top of those packed
rows: column names, row labels, and table operations such as "group by priority".

The analogy breaks down in one important way. A conveyor belt only works for jobs it was built
for. If your per-item work needs a decision that NumPy has no built-in operation for (say,
calling a web service for each row), you are back to the manual till, and wrapping that loop in
NumPy syntax won't speed it up. Vectorization is fast only when the whole computation can be
expressed as array operations.

## Where You've Seen This

Embeddings are arrays of floats, often 384 to 3,072 numbers per text (Module 03.02). Semantic
search scores a query against every document vector: one matrix-vector product, then top-k.
RAG evaluation results (Module 06.07), token cost reports (Module 14.03), and fine-tuning
datasets (Module 13) are tables, and pandas is how teams summarize them.

## How It Actually Works

### The problem

Step 4 of `main.py` does what every semantic search does: it compares one query vector against
5,000 document vectors of 384 numbers each and computes a score per document. That is
5,000 × 384 = 1,920,000 multiplications plus as many additions. A Python list of lists can do
it, but each number is a full Python object (24 bytes for the float plus an 8-byte pointer to
it in the list), and each multiply goes through the interpreter. The Run It output measures the
cost: about 0.19 s for the loop, against 0.32 ms for NumPy. At 0.19 s per query, a search
service could answer about five queries per second per CPU core, before doing anything else.

Reporting has the same shape of problem. "Breach rate per priority" over 500 tickets is a
`GROUP BY` query. Without pandas you would write dictionaries of counters by hand for every
report, and get the edge cases (missing groups, sorting, averages of booleans) slightly wrong
each time.

### Intuition, built step by step

**Step 1: one type, packed tightly.** `np.array([25, 90, 240, 480, 1500])` stores five 64-bit
integers in 40 consecutive bytes. The **dtype** (data type) records how to read those bytes:
`int64`, `float64`, `float32`, `bool`, and so on. Every element has the same dtype. That is
what allows compiled code to walk the memory without checking each element.

**Step 2: a shape on top of the bytes.** The **shape** is a tuple of sizes, one per
**dimension** (also called an **axis**). Shape `(5,)` is a 1-D array of 5 numbers. Shape
`(4, 3)` is a 2-D array with 4 rows and 3 columns. The same 12 numbers in memory can be viewed
as `(4, 3)`, `(3, 4)`, or `(12,)` without moving them; only the shape changes.

**Step 3: operations apply to every element.** `minutes / 60` divides all five values in one
call and returns a new array. This is called **vectorization**: you write the operation once,
on the whole array, and NumPy runs the loop in compiled code.

**Step 4: reductions collapse an axis.** A **reduction** turns many numbers into fewer: `sum`,
`mean`, `max`, `argmax`. On a 2-D array, `axis=0` collapses the rows (one result per column)
and `axis=1` collapses the columns (one result per row).

**Step 5: different shapes can still combine.** **Broadcasting** is NumPy's rule for combining
arrays of different shapes by repeating the smaller one, conceptually, without copying memory.
It is how `stats - stats.mean(axis=0)` subtracts one mean per column from every row.

**Step 6: labels on top.** A pandas **Series** is a 1-D array plus an **index** (a label per
row). A **DataFrame** is a set of Series that share one index, one per named column. Each
column has its own dtype, so a table can hold strings, dates, and floats side by side.

### Precise definitions

#### Shapes and axes

```mermaid
flowchart LR
    A["stats: shape (4, 3)<br/>4 tickets x 3 metrics"] -->|"mean(axis=0)<br/>collapse rows"| B["shape (3,)<br/>one mean per metric"]
    A -->|"sum(axis=1)<br/>collapse columns"| C["shape (4,)<br/>one total per ticket"]
```

*What to notice:* `axis=0` means "go down the rows" and removes the row dimension. Every
reduction (`sum`, `mean`, `max`, `argmax`) takes an `axis`.

#### Broadcasting rules

When shapes differ, NumPy stretches size-1 (or missing) dimensions to match, without copying
data. `(4, 3) - (3,)` subtracts the column means from every row; that's how step 2 standardizes
columns in one line. Rules: align shapes from the right, and dimensions must be equal or 1.

Spelled out as an algorithm, for two shapes A and B:

1. Write both shapes right-aligned. If one has fewer dimensions, pad it on the left with 1s.
2. Compare each pair of sizes, column by column. They are compatible if they are equal or if
   one of them is 1.
3. If any pair is incompatible, raise `ValueError: operands could not be broadcast together`.
4. The result's size in each dimension is the larger of the pair. A size-1 dimension is
   repeated to fill it.

#### Matrix multiplication with `@`

For a matrix **D** of shape (n, d) and a vector **q** of shape (d,), `D @ q` has shape (n,).
Entry i is the **dot product** of row i with q:

sᵢ = Σⱼ Dᵢⱼ · qⱼ

- n is the number of rows (documents), d the number of columns (dimensions per vector).
- Dᵢⱼ is the number in row i, column j. qⱼ is the j-th number of the query.
- Σⱼ means "add up over every column j from 1 to d".
- In words: multiply each document's numbers by the query's numbers position by position, and
  add the products. The inner sizes must match (d and d); the result keeps the outer size (n).

When every row and the query have length 1 (they are **L2-normalized**: the square root of the
sum of squares is 1), the dot product equals the **cosine similarity**, a score from −1 to 1
that measures how closely two vectors point in the same direction. Module 03.02 develops this.

### Worked examples by hand

#### Example 1: broadcasting shapes

| A | B | Right-aligned | Pairwise check | Result |
|---|---|---|---|---|
| (4, 3) | (3,) | (4, 3) vs (1, 3) | 4 vs 1 ok, 3 vs 3 ok | (4, 3) |
| (4, 3) | (4,) | (4, 3) vs (1, 4) | 3 vs 4 fails | error |
| (4, 3) | (4, 1) | (4, 3) vs (4, 1) | 4 vs 4 ok, 3 vs 1 ok | (4, 3) |
| (5000, 1) | (5000,) | (5000, 1) vs (1, 5000) | 5000 vs 1 ok, 1 vs 5000 ok | (5000, 5000) |

The second row is a common surprise: to subtract one number per *row* from a (4, 3) array, the
per-row values must have shape (4, 1), not (4,). `stats.mean(axis=1, keepdims=True)` returns
exactly that. The last row is the silent bug from Common Pitfalls: no error, just 25 million
numbers you didn't want.

#### Example 2: standardizing column 0

Step 2's first column holds first-response minutes for four tickets: 25, 90, 240, 1500.
**Standardizing** means subtracting the mean and dividing by the **standard deviation** (the
typical distance from the mean), so the column has mean 0 and spread 1. `np.std` uses the
population formula: the square root of the average squared deviation.

| Ticket | Value | Minus mean (463.75) | Squared | Divided by std (603.34) |
|---|---|---|---|---|
| 1 | 25 | −438.75 | 192,501.5625 | −0.73 |
| 2 | 90 | −373.75 | 139,689.0625 | −0.62 |
| 3 | 240 | −223.75 | 50,064.0625 | −0.37 |
| 4 | 1500 | 1,036.25 | 1,073,814.0625 | 1.72 |

- Mean: (25 + 90 + 240 + 1500) / 4 = 1855 / 4 = 463.75, the first value of the Run It line
  `column means (axis=0)`.
- Average squared deviation: 1,456,068.75 / 4 = 364,017.1875. Square root: about 603.34.
- The last column matches `standardized col 0  [-0.73 -0.62 -0.37  1.72]` in the Run It output.

The one line `(stats - stats.mean(axis=0)) / stats.std(axis=0)` does this for all three
columns at once: (4, 3) minus (3,) broadcasts, then (4, 3) divided by (3,) broadcasts again.
Feature scaling like this comes back in 02.02, where unscaled features break training.

#### Example 3: a 3×2 matrix-vector product, then top-k

Three documents, each a 2-number unit vector, and a query:

```text
D = [[1.0, 0.0],      q = [0.6, 0.8]
     [0.6, 0.8],
     [0.0, 1.0]]
```

Shapes: (3, 2) @ (2,). The inner sizes match (2 and 2), so the result has shape (3,).

| Row i | Dᵢ₁ · q₁ | Dᵢ₂ · q₂ | sᵢ |
|---|---|---|---|
| 0 | 1.0 × 0.6 = 0.60 | 0.0 × 0.8 = 0.00 | 0.60 |
| 1 | 0.6 × 0.6 = 0.36 | 0.8 × 0.8 = 0.64 | 1.00 |
| 2 | 0.0 × 0.6 = 0.00 | 1.0 × 0.8 = 0.80 | 0.80 |

Document 1 is identical to the query, so its cosine similarity is exactly 1. For the top 2:
`np.argsort(s)` returns the indices that would sort ascending, `[0, 2, 1]`. Reversing gives
`[1, 2, 0]`, and the first two are `[1, 2]`. Step 4 does the same with (5,000, 384) @ (384,),
which is 1,920,000 multiplications instead of 6.

#### Example 4: a groupby on 5 rows

Five tickets, with targets from `TARGET_MINUTES` (urgent 30, high 120):

| ticket_id | priority | minutes | target | breached (minutes > target) |
|---|---|---|---|---|
| T1 | urgent | 20 | 30 | False |
| T2 | urgent | 45 | 30 | True |
| T3 | high | 100 | 120 | False |
| T4 | high | 150 | 120 | True |
| T5 | high | 300 | 120 | True |

`df.groupby("priority").agg(tickets=("ticket_id", "count"), median_minutes=("minutes", "median"), breach_rate=("breached", "mean"))`
runs in three phases, called **split-apply-combine**:

1. **Split** the rows by priority: urgent = {T1, T2}, high = {T3, T4, T5}.
2. **Apply** each aggregation to each group:
   - urgent: count 2; median of 20 and 45 is (20 + 45) / 2 = 32.5; the mean of
     [False, True] is (0 + 1) / 2 = 0.5, because True counts as 1.
   - high: count 3; median of 100, 150, 300 is 150; breach rate is (0 + 1 + 1) / 3 ≈ 0.67.
3. **Combine** the results into a new DataFrame with one row per group, indexed by priority:

| priority | tickets | median_minutes | breach_rate |
|---|---|---|---|
| high | 3 | 150.0 | 0.67 |
| urgent | 2 | 32.5 | 0.50 |

Notice the row order: `groupby` sorts group keys alphabetically by default, so `high` comes
before `urgent`. That is why `main.py` calls `.reindex(PRIORITY_ORDER)` to put rows in business
order. Notice also that the mean of a boolean column is a rate. Step 7 uses exactly this trick
to produce the `breach_rate` column.

### Vectorization, measured

Step 4 scores 5,000 random 384-dimensional vectors against a query:

- A Python loop over 500 rows, scaled to 5,000: about 0.19 s.
- `docs @ query` (matrix-vector product): about 0.32 ms.
- About 580× faster, with the same answer (`np.allclose`).

`@` is matrix multiplication. With L2-normalized vectors, `docs @ query` gives the cosine
similarity of the query with every document (03.02, 05.02). That one line is the core of
brute-force semantic search.

Memory tells the same story. The `float32` document matrix holds 1,920,000 numbers × 4 bytes =
7,680,000 bytes, about 7.7 MB. The same numbers as Python floats in lists would take at least
32 bytes each (the object plus the pointer to it), about 61 MB. Smaller, contiguous data also
fits better in CPU caches, which is part of the speedup.

### Top-k

`np.argsort(scores)[::-1][:k]` sorts everything, which is O(n log n). `np.argpartition(scores, -k)[-k:]`
finds the k largest in O(n) without ordering them; then you sort only those k. For a
million-vector index that difference matters. Exercise 2 implements it.

For n = 1,000,000, log₂ n is about 20, so a full sort does roughly 20 times more comparison
work per element than a single partition pass. `argpartition` guarantees only that the k
largest end up in the last k positions, in no particular order, so sort those k afterwards.

### Views and copies

Basic slicing (`stats[:, 0]`, `minutes[1:3]`) returns a **view**: a new shape over the same
memory, so writing to the view changes the original. Indexing with a boolean mask or a list of
indices (`minutes[breached]`, `scores[top3]`) returns a **copy**. This matters when you modify
data, and it is the root of pandas' copy-on-write change below.

### pandas essentials used here

| Task | pandas | SQL equivalent |
|---|---|---|
| filter | `df[(df.priority == "urgent") & (df.channel == "chat")]` | `WHERE ... AND ...` |
| derive column | `df["breached"] = df.minutes > df.target` | computed column |
| map values | `df.priority.map(TARGET_MINUTES)` | `CASE` / join to lookup |
| group | `df.groupby("priority").agg(tickets=("ticket_id", "count"))` | `GROUP BY` |
| cross-tab | `pd.pivot_table(df, index=..., columns=..., aggfunc="count")` | pivot |
| join | `df.merge(owners, on="category", how="left")` | `LEFT JOIN` |
| time buckets | `df.set_index("created_at").resample("W")` | `GROUP BY week` |

Use `&` and `|` (with parentheses) for element-wise logic. `and` and `or` don't work on Series.
Python's `and` asks "is this whole object true?", which has no single answer for a column of
500 booleans, so pandas raises an error. The parentheses are needed because `&` binds more
tightly than `==`.

**Version note:** pandas 3 makes copy-on-write the default and uses a dedicated string dtype
(`str`, visible in step 5). Older tutorials that rely on chained assignment
(`df[mask]["col"] = x`) don't work. Use `df.loc[mask, "col"] = x`.

With **copy-on-write**, any DataFrame produced from another behaves as an independent copy;
pandas delays the actual copying until someone writes. `df[mask]` produces a new object, so
assigning into it changes only that temporary object. `df.loc[mask, "col"] = x` is a single
operation on `df` itself.

### Why it is designed this way

- **Homogeneous arrays instead of lists.** A list can hold anything, so every operation must
  check every element. Fixing one dtype per array lets NumPy hand the whole buffer to compiled
  routines, including CPU vector instructions that process several numbers per instruction.
- **Broadcasting instead of explicit tiling.** You could build a (4, 3) array of repeated means
  with `np.tile` and subtract it. Broadcasting gives the same result without allocating the
  repeated copy, which matters when the arrays are large.
- **Columns instead of rows in pandas.** Analytics reads a few columns across many rows. Storing
  each column as its own array makes `df["minutes"].median()` a single vectorized call, the same
  reason analytical databases use columnar storage.

### Variants and related ideas

- **PyTorch tensors** (02.05) are NumPy-style arrays that can live on a GPU and track gradients.
  Shapes, dtypes, broadcasting, and `@` work the same way.
- **Approximate nearest neighbor indexes** (Module 05) replace the brute-force `docs @ query`
  when the collection is too large to scan, trading a little accuracy for speed.
- **Polars and DuckDB** are dataframe and SQL engines for larger-than-comfortable tables. The
  split-apply-combine and join ideas carry over directly.
- **`float16` and `bfloat16`** halve memory again and appear in model weights (Module 13).

### Failure modes and limits

- **Silent broadcasting.** A shape mismatch that happens to be compatible produces a wrong
  result with no error. Assert on `.shape` in code that combines arrays.
- **Integer truncation and overflow.** Integer arrays drop fractions on assignment, and fixed-size
  integers wrap around on overflow instead of growing like Python's `int`.
- **`float32` precision.** It keeps about 7 significant decimal digits. That is enough for
  embeddings but not for money; that is why step 4 compares with tolerances in `np.allclose`.
- **Memory.** A pandas DataFrame lives entirely in RAM, and intermediate results are often
  copies. A file that is 1 GB on disk can need several GB while you work on it.
- **Non-vectorizable work.** `df.apply(some_python_function, axis=1)` runs a Python loop under
  the hood. It is convenient, but it is not fast.

### Check your understanding

1. What is the shape of `a - b` when `a` has shape (10, 384) and `b` has shape (384,)? What
   about shape (10,)?

   <details><summary>Answer</summary>

   With (384,), the result is (10, 384): right-aligned, 384 matches 384 and the missing
   dimension is treated as 1. With (10,), it is an error: 384 vs 10 are unequal and neither is 1.
   Reshape `b` to (10, 1) to subtract one value per row.

   </details>

2. Compute `D @ q` for `D = [[1, 2], [3, 4], [5, 6]]` and `q = [1, -1]`. What is the result's
   shape?

   <details><summary>Answer</summary>

   Row 0: 1×1 + 2×(−1) = −1. Row 1: 3×1 + 4×(−1) = −1. Row 2: 5×1 + 6×(−1) = −1. The result is
   `[-1, -1, -1]` with shape (3,).

   </details>

3. You add a sixth ticket to the groupby example: urgent, 25 minutes. What are the new urgent
   count, median, and breach rate?

   <details><summary>Answer</summary>

   Count 3. Sorted minutes are 20, 25, 45, so the median is 25. Breached values are False,
   False, True, so the breach rate is 1/3 ≈ 0.33.

   </details>

4. Why does `df[df.priority == "urgent"]["breached"] = False` leave `df` unchanged in pandas 3?

   <details><summary>Answer</summary>

   `df[mask]` creates a new DataFrame, and under copy-on-write it behaves as an independent
   copy. The assignment modifies that temporary copy, which is then discarded.
   `df.loc[mask, "breached"] = False` modifies `df` in a single step.

   </details>

5. When would vectorizing with NumPy *not* make code faster?

   <details><summary>Answer</summary>

   When the per-element work can't be expressed as array operations, for example a network call
   or arbitrary Python logic per row. Wrapping it in `np.vectorize` or `df.apply` still runs a
   Python loop.

   </details>

## Code Walkthrough

- `numpy_basics()` builds 1-D and 2-D arrays from first-response times and shows reductions, broadcasting, masks, and top-k.
- `loop_vs_vectorized()` uses `np.random.default_rng(seed=7)` (the modern, reproducible random API) and `float32`, the usual dtype for embeddings.
- `pandas_report()` reads `data/support_tickets.csv` with `parse_dates`, derives `target_minutes` and `breached`, and builds the SLA report with **named aggregation** (`tickets=("ticket_id", "count")`), which gives readable column names.
- `.reindex(PRIORITY_ORDER)` orders rows by business priority instead of alphabetically.

## Run It

```bash
uv run python modules/01-python-for-developers/10-numpy-and-pandas/main.py
```

Output (captured in CI; timings vary):

```text
[Step 2] 2-D arrays, axes, and broadcasting
------------------------------------------------------------------------
  shape (rows, cols)           (4, 3)
  column means (axis=0)        [463.75   4.     3.25]
  row sums (axis=1)            [  32.   98.  246. 1508.]
  standardized col 0           [-0.73 -0.62 -0.37  1.72]
...
[Step 4] Loop vs. vectorized: score 5,000 vectors of 384 dimensions
------------------------------------------------------------------------
  python loop (estimated)      0.19 s
  numpy docs @ query           0.32 ms
  speedup                      582x
  same answer?                 True
...
[Step 7] groupby: the SLA report per priority
------------------------------------------------------------------------
          tickets  median_minutes  breach_rate  avg_satisfaction
priority
urgent         36            17.5         0.25              3.69
high          103            52.0         0.25              3.53
medium        177           176.0         0.12              3.74
low           184           284.0         0.03              3.68

[Step 8] Pivot and resample
------------------------------------------------------------------------
priority        urgent  high  medium  low
category
account              0     1      13   35
billing              1    15      38    7
product_defect      32    49       2    0
returns              0     1      13   91
shipping             3    37     100    7
sizing               0     0      11   44
  tickets per week (first 4)   [32, 59, 60, 52]
```

The report shows something worth noticing: urgent and high tickets breach their SLA a quarter
of the time, but low-priority tickets almost never do. The fast lanes are the ones under strain.

## Experiment

1. In step 4, change the dimension from 384 to 3,072 (the size of some API embedding models). How does each timing change?
2. Replace `docs @ query` with `(docs * query).sum(axis=1)`. Same result? Which is faster, and why?
3. Add a `channel` level to the groupby in step 7 (`groupby(["priority", "channel"])`). Which channel breaches urgent SLAs most?
4. Try `df[df.priority == "urgent"]["breached"] = False`, then `df.loc[df.priority == "urgent", "breached"] = False`. Which one changes `df` under pandas 3?

## Exercises

Open `exercises.py`.

1. **Easy:** `l2_normalize(matrix)`: unit-length rows, with zero rows left as zeros (used for cosine similarity in 03.02).
2. **Medium:** `top_k(scores, k)` with `argpartition`.
3. **Hard:** `sla_report(df, targets)`: count, breach rate, p90, and worst channel per priority, without mutating the input.

```bash
uv run pytest modules/01-python-for-developers/10-numpy-and-pandas --target=exercises
```

## Common Pitfalls

- **Python loops over arrays.** If you write `for i in range(len(arr))`, look for the vectorized form first.
- **Silent broadcasting.** `(5000, 1) - (5000,)` broadcasts to `(5000, 5000)`, which is 25 million numbers. Check `.shape` when results look wrong.
- **Integer dtypes truncate.** An `int64` array can't hold `0.5`. Assigning `arr[0] = 0.5` silently stores `0`.
- **`and`/`or` on Series.** Use `&`, `|`, and `~` with parentheses.
- **Chained assignment** (`df[a][b] = x`). Under pandas 3's copy-on-write it changes nothing. Use `.loc`.
- **Forgetting that groupby sorts keys.** Group rows come out in alphabetical order unless you pass `sort=False` or `.reindex(...)` afterwards, as step 7 does.
- **Modifying a NumPy slice by accident.** `col = stats[:, 0]; col -= col.mean()` changes `stats` too, because basic slices are views. Call `.copy()` when you need independence.

## Industry Reality Check

- **Established:** NumPy as the shared array format for every Python ML library, and pandas for analysis and reporting.
- **Emerging:** faster dataframe engines (Polars, DuckDB) for large data, and Arrow as the common in-memory format. pandas 3 uses Arrow-backed strings.
- **Likely hype:** "you need a GPU for vector math." For up to a few million embeddings, NumPy on a CPU scores a query in milliseconds. Module 05 measures when an approximate index becomes worth it.

## Key Takeaways

- NumPy arrays are typed memory plus a shape. Vectorized operations ran about 580× faster than the Python loop here.
- Broadcasting aligns shapes from the right. Check `.shape` whenever results look wrong.
- `docs @ query` on normalized vectors is semantic search. `argpartition` finds the top-k in O(n).
- pandas maps directly onto SQL ideas: filter, derive, group, pivot, join, and resample.
- pandas 3 uses copy-on-write: modify data with `.loc`, not chained indexing.

## Go Deeper

- 🛠 **NumPy: the absolute basics for beginners**, NumPy documentation (Beginner). Arrays, shapes, indexing, and broadcasting, with pictures. [numpy.org](https://numpy.org/doc/stable/user/absolute_beginners.html)
- 🛠 **NumPy: Broadcasting**, NumPy documentation (Intermediate). The exact rules, with diagrams. [numpy.org](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- 🛠 **10 minutes to pandas**, pandas documentation (Beginner). A fast tour of selection, grouping, merging, and time series. [pandas.pydata.org](https://pandas.pydata.org/docs/user_guide/10min.html)
- 📘 **Python for Data Analysis, 3rd edition**, Wes McKinney (Intermediate). A full book on NumPy and pandas by pandas' creator, free to read online. [wesmckinney.com](https://wesmckinney.com/book/)

## Next

[02.01 — AI vs. ML vs. Deep Learning vs. Generative AI](../../02-ai-foundations/01-ai-ml-dl-genai/README.md)
