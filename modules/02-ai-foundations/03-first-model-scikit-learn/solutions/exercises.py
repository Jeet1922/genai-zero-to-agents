"""Reference solutions for 02.03."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline


def regression_r2(x: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=seed)
    model = LinearRegression().fit(x_train, y_train)
    return float(r2_score(y_test, model.predict(x_test)))


def priority_model() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def predict_with_threshold(
    model: Pipeline, x: np.ndarray, threshold: float, positive: int = 0
) -> np.ndarray:
    classes = list(model.classes_)
    other = classes[1 - classes.index(positive)]
    p_positive = model.predict_proba(x)[:, classes.index(positive)]
    return np.where(p_positive >= threshold, positive, other)
