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

## The Big Idea (Plain English)

A Python loop over numbers is a cashier ringing up groceries one item at a time. NumPy is the
conveyor belt and scanner: you hand over the whole cart and it comes back totaled, hundreds of
times faster. pandas is a spreadsheet you drive with commands instead of a mouse.

## Where You've Seen This

Embeddings are arrays of floats, often 384 to 3,072 numbers per text (Module 03.02). Semantic
search scores a query against every document vector: one matrix-vector product, then top-k.
RAG evaluation results (Module 06.07), token cost reports (Module 14.03), and fine-tuning
datasets (Module 13) are tables, and pandas is how teams summarize them.

## How It Actually Works

### Shapes and axes

```mermaid
flowchart LR
    A["stats: shape (4, 3)<br/>4 tickets x 3 metrics"] -->|"mean(axis=0)<br/>collapse rows"| B["shape (3,)<br/>one mean per metric"]
    A -->|"sum(axis=1)<br/>collapse columns"| C["shape (4,)<br/>one total per ticket"]
```

*What to notice:* `axis=0` means "go down the rows" and removes the row dimension. Every
reduction (`sum`, `mean`, `max`, `argmax`) takes an `axis`.

### Broadcasting

When shapes differ, NumPy stretches size-1 (or missing) dimensions to match, without copying
data. `(4, 3) - (3,)` subtracts the column means from every row; that's how step 2 standardizes
columns in one line. Rules: align shapes from the right, and dimensions must be equal or 1.

### Vectorization, measured

Step 4 scores 5,000 random 384-dimensional vectors against a query:

- A Python loop over 500 rows, scaled to 5,000: about 0.19 s.
- `docs @ query` (matrix-vector product): about 0.32 ms.
- About 580× faster, with the same answer (`np.allclose`).

`@` is matrix multiplication. With L2-normalized vectors, `docs @ query` gives the cosine
similarity of the query with every document (03.02, 05.02). That one line is the core of
brute-force semantic search.

### Top-k

`np.argsort(scores)[::-1][:k]` sorts everything, which is O(n log n). `np.argpartition(scores, -k)[-k:]`
finds the k largest in O(n) without ordering them; then you sort only those k. For a
million-vector index that difference matters. Exercise 2 implements it.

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

**Version note:** pandas 3 makes copy-on-write the default and uses a dedicated string dtype
(`str`, visible in step 5). Older tutorials that rely on chained assignment
(`df[mask]["col"] = x`) don't work. Use `df.loc[mask, "col"] = x`.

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
