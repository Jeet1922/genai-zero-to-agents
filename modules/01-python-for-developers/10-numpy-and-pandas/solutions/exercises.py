"""Reference solutions for 01.10."""

import numpy as np
import pandas as pd


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.where(norms == 0, 0.0, matrix / np.where(norms == 0, 1.0, norms))


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=int)
    candidates = np.argpartition(scores, -k)[-k:]  # the k largest, in no particular order
    return candidates[np.argsort(scores[candidates])[::-1]]


def sla_report(df: pd.DataFrame, targets: dict[str, int]) -> pd.DataFrame:
    data = df.assign(breached=df["first_response_minutes"] > df["priority"].map(targets))
    summary = data.groupby("priority").agg(
        tickets=("first_response_minutes", "size"),
        breach_rate=("breached", "mean"),
        p90_minutes=("first_response_minutes", lambda s: s.quantile(0.9)),
    )
    by_channel = data.groupby(["priority", "channel"])["breached"].mean().reset_index()
    by_channel = by_channel.sort_values(
        ["priority", "breached", "channel"], ascending=[True, False, True]
    )
    summary["worst_channel"] = by_channel.groupby("priority")["channel"].first()
    order = [p for p in targets if p in summary.index]
    return summary.loc[order]
