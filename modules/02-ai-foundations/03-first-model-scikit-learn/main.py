"""02.03: Your first models with scikit-learn: linear and logistic regression.

Three real problems, one API (fit / predict): (1) linear regression predicting diabetes
progression from 10 clinical measurements, (2) logistic regression classifying breast tumors as
malignant or benign, and (3) a text classifier that routes our support tickets, built from a
TF-IDF vectorizer and logistic regression in one Pipeline.

Run it with:
    uv run python modules/02-ai-foundations/03-first-model-scikit-learn/main.py
"""

import csv

from common import exit_missing, run_main
from common.config import DATA_DIR
from common.utils import banner, show, step, table

try:
    import numpy as np
    from sklearn.datasets import load_breast_cancer, load_diabetes
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    exit_missing(exc, "ml")

SEED = 42


def load_tickets() -> tuple[list[str], list[str]]:
    with (DATA_DIR / "support_tickets.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [f"{r['subject']}. {r['body']}" for r in rows], [r["category"] for r in rows]


def ticket_router() -> Pipeline:
    """Text in, category out: the vectorizer turns text into numbers; the model learns weights."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000),
    )


def main() -> None:
    banner("02.03 Your first models with scikit-learn")

    step(1, "Regression: predict diabetes progression one year out")
    data = load_diabetes()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED
    )
    show("examples / features", f"{data.data.shape[0]} / {data.data.shape[1]}")
    reg = LinearRegression().fit(x_train, y_train)
    pred = reg.predict(x_test)
    show(
        "R^2 on test set", f"{r2_score(y_test, pred):.3f}  (1.0 = perfect, 0 = predicting the mean)"
    )
    show("mean absolute error", f"{mean_absolute_error(y_test, pred):.1f} (target ranges 25-346)")
    baseline = np.full_like(y_test, y_train.mean())
    show("baseline MAE (always mean)", f"{mean_absolute_error(y_test, baseline):.1f}")
    weights = sorted(zip(data.feature_names, reg.coef_, strict=True), key=lambda p: -abs(p[1]))
    show("largest weights", ", ".join(f"{n}={w:+.0f}" for n, w in weights[:3]))

    step(2, "Classification: malignant or benign tumor")
    data = load_breast_cancer()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target
    )
    show("examples / features", f"{data.data.shape[0]} / {data.data.shape[1]}")
    unscaled = LogisticRegression(max_iter=5000).fit(x_train, y_train)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(x_train, y_train)
    show("accuracy, raw features", f"{accuracy_score(y_test, unscaled.predict(x_test)):.3f}")
    show("accuracy, scaled pipeline", f"{accuracy_score(y_test, clf.predict(x_test)):.3f}")
    show("majority-class baseline", f"{max(y_test.mean(), 1 - y_test.mean()):.3f}")
    proba = clf.predict_proba(x_test[:3])[:, 1]
    show("P(benign) for 3 test cases", [round(float(p), 3) for p in proba])

    step(3, "Text classification: route support tickets")
    texts, labels = load_tickets()
    t_train, t_test, l_train, l_test = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    router = ticket_router().fit(t_train, l_train)
    show(
        "accuracy on 100 held-out tickets", f"{accuracy_score(l_test, router.predict(t_test)):.3f}"
    )
    vectorizer, model = (
        router.named_steps["tfidfvectorizer"],
        router.named_steps["logisticregression"],
    )
    show("vocabulary size (1-2 word terms)", len(vectorizer.vocabulary_))
    terms = np.array(vectorizer.get_feature_names_out())
    table(
        ["category", "highest-weight terms"],
        [
            [c, ", ".join(terms[np.argsort(model.coef_[i])[-4:][::-1]])]
            for i, c in enumerate(model.classes_)
        ],
    )
    new = ["My card shows two payments for the same jacket", "The zipper fell off after one hike"]
    for text, label in zip(new, router.predict(new), strict=True):
        show(f"  {text[:34]!r}", label)


if __name__ == "__main__":
    run_main(main)
