from types import ModuleType

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def test_ticket_router_is_accurate(lesson):
    m = lesson("main.py")
    texts, labels = m.load_tickets()
    x_tr, x_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, random_state=0, stratify=labels
    )
    router = m.ticket_router().fit(x_tr, y_tr)
    assert (router.predict(x_te) == np.array(y_te)).mean() > 0.9


def test_main_runs(lesson, capsys):
    lesson("main.py").main()
    assert "[Step 3]" in capsys.readouterr().out


def test_regression_r2(exercises: ModuleType):
    data = load_diabetes()
    r2 = exercises.regression_r2(data.data, data.target, seed=0)
    assert isinstance(r2, float) and 0.2 < r2 < 0.7


def test_priority_model(exercises: ModuleType, lesson):
    texts, _ = lesson("main.py").load_tickets()
    import csv

    from common.config import DATA_DIR

    with (DATA_DIR / "support_tickets.csv").open(encoding="utf-8") as f:
        priorities = [r["priority"] for r in csv.DictReader(f)]
    x_tr, x_te, y_tr, y_te = train_test_split(
        texts, priorities, test_size=0.2, random_state=0, stratify=priorities
    )
    model = exercises.priority_model()
    assert not hasattr(model, "classes_")  # unfitted
    model.fit(x_tr, y_tr)
    assert (model.predict(x_te) == np.array(y_te)).mean() > 0.55


def test_predict_with_threshold(exercises: ModuleType):
    data = load_breast_cancer()  # class 0 = malignant
    x_tr, x_te, y_tr, y_te = train_test_split(
        data.data, data.target, random_state=0, stratify=data.target
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(x_tr, y_tr)
    strict = exercises.predict_with_threshold(model, x_te, threshold=0.9, positive=0)
    lenient = exercises.predict_with_threshold(model, x_te, threshold=0.1, positive=0)
    assert set(np.unique(lenient)) <= {0, 1}
    assert (lenient == 0).sum() >= (strict == 0).sum()
    recall = lambda pred: ((pred == 0) & (y_te == 0)).sum() / (y_te == 0).sum()  # noqa: E731
    assert recall(lenient) >= recall(strict)
