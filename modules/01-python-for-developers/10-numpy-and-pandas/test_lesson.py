from types import ModuleType

import numpy as np
import pandas as pd
import pytest


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    out = capsys.readouterr().out
    assert "[Step 9]" in out
    assert any("same answer?" in line and line.endswith("True") for line in out.splitlines())


def test_l2_normalize(exercises: ModuleType):
    m = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0]])
    out = exercises.l2_normalize(m)
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(m[0], [3.0, 4.0])  # input untouched
    rng = np.random.default_rng(0)
    big = exercises.l2_normalize(rng.normal(size=(50, 16)))
    np.testing.assert_allclose(np.linalg.norm(big, axis=1), 1.0)


def test_top_k(exercises: ModuleType):
    scores = np.array([0.12, 0.87, 0.45, 0.91, 0.33, 0.78])
    assert exercises.top_k(scores, 3).tolist() == [3, 1, 5]
    assert exercises.top_k(scores, 10).tolist() == [3, 1, 5, 2, 4, 0]
    assert exercises.top_k(scores, 0).tolist() == []


@pytest.fixture
def tickets() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "priority": ["urgent", "urgent", "urgent", "low", "low", "high"],
            "channel": ["chat", "email", "email", "email", "chat", "phone"],
            "first_response_minutes": [10, 50, 20, 2000, 100, 130],
        }
    )


def test_sla_report(exercises: ModuleType, tickets):
    targets = {"urgent": 30, "high": 120, "medium": 480, "low": 1440}
    before = tickets.copy()
    report = exercises.sla_report(tickets, targets)
    assert list(report.index) == ["urgent", "high", "low"]
    assert report.loc["urgent", "tickets"] == 3
    assert report.loc["urgent", "breach_rate"] == pytest.approx(1 / 3)
    assert report.loc["urgent", "worst_channel"] == "email"
    assert report.loc["low", "worst_channel"] == "email"
    assert report.loc["high", "breach_rate"] == 1.0
    assert report.loc["urgent", "p90_minutes"] == pytest.approx(44.0)
    pd.testing.assert_frame_equal(tickets, before)
