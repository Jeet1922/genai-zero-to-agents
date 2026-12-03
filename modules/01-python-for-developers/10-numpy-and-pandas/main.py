"""01.10: NumPy and pandas essentials for AI work.

NumPy: arrays, dtypes, shapes, vectorized math, broadcasting, boolean masks, and top-k, ending
with a timed comparison of a Python loop vs. one matrix multiply for scoring 5,000 "embedding"
vectors (the core of semantic search in Module 05). pandas: load the 500 support tickets, then
filter, group, pivot, join, and resample them into an SLA report.

Run it with:
    uv run python modules/01-python-for-developers/10-numpy-and-pandas/main.py
    # or
    make run-lesson LESSON=01-python-for-developers/10-numpy-and-pandas
"""

import time

from common import exit_missing, run_main
from common.config import DATA_DIR
from common.utils import banner, show, step

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    exit_missing(exc, "python")

TARGET_MINUTES = {"urgent": 30, "high": 120, "medium": 480, "low": 1440}
PRIORITY_ORDER = ["urgent", "high", "medium", "low"]


def numpy_basics() -> None:
    step(1, "Arrays: one dtype, a shape, and vectorized math")
    minutes = np.array([25, 90, 240, 480, 1500])
    show("array", minutes)
    show("dtype / shape", f"{minutes.dtype} / {minutes.shape}")
    show("minutes / 60 (no loop)", np.round(minutes / 60, 2))
    stats = [float(minutes.mean()), float(np.median(minutes)), float(np.percentile(minutes, 90))]
    show("mean, median, p90", stats)

    step(2, "2-D arrays, axes, and broadcasting")
    # rows = tickets, columns = [first_response_minutes, replies, satisfaction]
    stats = np.array([[25, 2, 5], [90, 4, 4], [240, 3, 3], [1500, 7, 1]], dtype=float)
    show("shape (rows, cols)", stats.shape)
    show("column means (axis=0)", stats.mean(axis=0))
    show("row sums (axis=1)", stats.sum(axis=1))
    # Broadcasting: a (4, 3) array minus a (3,) array subtracts per column.
    standardized = (stats - stats.mean(axis=0)) / stats.std(axis=0)
    show("standardized col 0", np.round(standardized[:, 0], 2))

    step(3, "Boolean masks and top-k")
    breached = minutes > 120
    show("mask minutes > 120", breached)
    show("minutes[mask]", minutes[breached])
    scores = np.array([0.12, 0.87, 0.45, 0.91, 0.33, 0.78])
    top3 = np.argsort(scores)[::-1][:3]
    show("top-3 indices by score", top3)
    show("their scores", scores[top3])


def loop_vs_vectorized() -> None:
    step(4, "Loop vs. vectorized: score 5,000 vectors of 384 dimensions")
    rng = np.random.default_rng(seed=7)
    docs = rng.normal(size=(5_000, 384)).astype(np.float32)
    query = rng.normal(size=384).astype(np.float32)

    start = time.perf_counter()
    loop_scores = [
        sum(float(d) * float(q) for d, q in zip(doc, query, strict=True)) for doc in docs[:500]
    ]
    loop_s = (time.perf_counter() - start) * 10  # measured on 500 rows, scaled to 5,000

    start = time.perf_counter()
    vec_scores = docs @ query  # one matrix-vector product: (5000, 384) @ (384,) -> (5000,)
    vec_s = time.perf_counter() - start

    show("python loop (estimated)", f"{loop_s:.2f} s")
    show("numpy docs @ query", f"{vec_s * 1000:.2f} ms")
    show("speedup", f"{loop_s / vec_s:,.0f}x")
    show("same answer?", bool(np.allclose(loop_scores, vec_scores[:500], rtol=1e-3, atol=1e-3)))


def pandas_report() -> None:
    step(5, "pandas: load and inspect the tickets")
    df = pd.read_csv(DATA_DIR / "support_tickets.csv", parse_dates=["created_at"])
    show("shape", df.shape)
    show("columns", list(df.columns))
    show(
        "dtypes (sample)",
        df.dtypes[["created_at", "priority", "first_response_minutes"]].astype(str).to_dict(),
    )
    print(
        df[["ticket_id", "category", "priority", "first_response_minutes"]]
        .head(3)
        .to_string(index=False)
    )

    step(6, "Filter, count, and derive columns")
    urgent_chat = df[(df["priority"] == "urgent") & (df["channel"] == "chat")]
    show("urgent tickets via chat", len(urgent_chat))
    show("category counts", df["category"].value_counts().to_dict())
    df["target_minutes"] = df["priority"].map(TARGET_MINUTES)
    df["breached"] = df["first_response_minutes"] > df["target_minutes"]
    show("overall breach rate", f"{df['breached'].mean():.1%}")

    step(7, "groupby: the SLA report per priority")
    report = (
        df.groupby("priority")
        .agg(
            tickets=("ticket_id", "count"),
            median_minutes=("first_response_minutes", "median"),
            breach_rate=("breached", "mean"),
            avg_satisfaction=("satisfaction", "mean"),
        )
        .reindex(PRIORITY_ORDER)
        .round(2)
    )
    print(report.to_string())

    step(8, "Pivot and resample")
    pivot = pd.pivot_table(
        df, index="category", columns="priority", values="ticket_id", aggfunc="count", fill_value=0
    )
    print(pivot[PRIORITY_ORDER].to_string())
    weekly = df.set_index("created_at").resample("W")["ticket_id"].count()
    show("tickets per week (first 4)", weekly.head(4).tolist())

    step(9, "Join with another table")
    owners = pd.DataFrame(
        {
            "category": ["shipping", "returns", "billing"],
            "team": ["Logistics", "Returns", "Finance"],
        }
    )
    joined = df.merge(owners, on="category", how="left")
    joined["team"] = joined["team"].fillna("General support")
    show("tickets per team", joined["team"].value_counts().to_dict())


def main() -> None:
    banner("01.10 NumPy and pandas essentials")
    show("numpy / pandas", f"{np.__version__} / {pd.__version__}")
    numpy_basics()
    loop_vs_vectorized()
    pandas_report()


if __name__ == "__main__":
    run_main(main)
