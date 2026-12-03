"""02.06: Overfitting, train/validation/test splits, and evaluation metrics.

Shows overfitting happen (a decision tree that memorizes its training data), how a validation
set and cross-validation catch it, and which metrics to trust: confusion matrix, precision,
recall, F1, ROC-AUC, the effect of the decision threshold, and why accuracy lies when one
class is rare (detecting urgent support tickets).

Run it with:
    uv run python modules/02-ai-foundations/06-overfitting-and-evaluation/main.py
"""

import csv

from common import exit_missing, run_main
from common.config import DATA_DIR
from common.utils import banner, show, step, table

try:
    import numpy as np
    from sklearn.datasets import load_breast_cancer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
except ImportError as exc:
    exit_missing(exc, "ml")

SEED = 0


def three_way_split(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    """60% train / 20% validation / 20% test, stratified so each part has the same class mix."""
    x_tmp, x_test, y_tmp, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_tmp, y_tmp, test_size=0.25, random_state=SEED, stratify=y_tmp
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def main() -> None:
    banner("02.06 Overfitting, splits, and metrics")
    data = load_breast_cancer()
    # Make "malignant" the positive class (1): it's the case we must not miss.
    x, y = data.data, 1 - data.target
    x_train, x_val, x_test, y_train, y_val, y_test = three_way_split(x, y)

    step(1, "Three splits with three jobs")
    table(
        ["split", "rows", "malignant share", "used for"],
        [
            ["train", len(y_train), f"{y_train.mean():.2f}", "fitting parameters"],
            [
                "validation",
                len(y_val),
                f"{y_val.mean():.2f}",
                "choosing settings (depth, threshold)",
            ],
            ["test", len(y_test), f"{y_test.mean():.2f}", "one final, honest estimate"],
        ],
    )

    step(2, "Overfitting: deeper trees memorize the training data")
    rows = []
    for depth in (1, 2, 3, 5, 8, None):
        tree = DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(x_train, y_train)
        rows.append(
            [
                depth or "unlimited",
                f"{tree.score(x_train, y_train):.3f}",
                f"{tree.score(x_val, y_val):.3f}",
                tree.get_n_leaves(),
            ]
        )
    table(["max_depth", "train acc", "validation acc", "leaves"], rows)
    print("  Train accuracy climbs to 1.000 while validation stalls: that gap is overfitting.")

    step(3, "Cross-validation: a more stable estimate than one split")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    scores = cross_val_score(model, x_train, y_train, cv=5, scoring="recall")
    show("5-fold recall scores", [round(float(s), 3) for s in scores])
    show("mean +/- std", f"{scores.mean():.3f} +/- {scores.std():.3f}")

    step(4, "Metrics for the malignant class on the test set")
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    table(
        ["", "predicted benign", "predicted malignant"],
        [["actually benign", tn, fp], ["actually malignant", fn, tp]],
    )
    show("accuracy", f"{accuracy_score(y_test, pred):.3f}")
    show(
        "precision  tp/(tp+fp)",
        f"{precision_score(y_test, pred):.3f}  of flagged tumors, share truly malignant",
    )
    show(
        "recall     tp/(tp+fn)",
        f"{recall_score(y_test, pred):.3f}  of malignant tumors, share we caught",
    )
    show("F1 (harmonic mean)", f"{f1_score(y_test, pred):.3f}")
    show("ROC-AUC", f"{roc_auc_score(y_test, proba):.3f}  (threshold-free ranking quality)")

    step(5, "The threshold trades precision for recall")
    rows = []
    for threshold in (0.9, 0.5, 0.2, 0.05):
        p = (proba >= threshold).astype(int)
        rows.append(
            [
                threshold,
                int(p.sum()),
                f"{precision_score(y_test, p, zero_division=0):.3f}",
                f"{recall_score(y_test, p):.3f}",
            ]
        )
    table(["threshold", "flagged", "precision", "recall"], rows)

    step(6, "The accuracy trap: detecting rare urgent tickets")
    with (DATA_DIR / "support_tickets.csv").open(encoding="utf-8") as f:
        tickets = list(csv.DictReader(f))
    texts = [f"{t['subject']}. {t['body']}" for t in tickets]
    urgent = np.array([t["priority"] == "urgent" for t in tickets], dtype=int)
    t_tr, t_te, u_tr, u_te = train_test_split(
        texts, urgent, test_size=0.3, random_state=SEED, stratify=urgent
    )
    show("urgent share", f"{urgent.mean():.1%}")
    always_no = np.zeros_like(u_te)
    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    ).fit(t_tr, u_tr)
    learned = clf.predict(t_te)
    table(
        ["model", "accuracy", "recall (urgent)", "precision (urgent)"],
        [
            [
                "always 'not urgent'",
                f"{accuracy_score(u_te, always_no):.3f}",
                f"{recall_score(u_te, always_no):.3f}",
                "n/a",
            ],
            [
                "TF-IDF + logistic",
                f"{accuracy_score(u_te, learned):.3f}",
                f"{recall_score(u_te, learned):.3f}",
                f"{precision_score(u_te, learned):.3f}",
            ],
        ],
    )


if __name__ == "__main__":
    run_main(main)
