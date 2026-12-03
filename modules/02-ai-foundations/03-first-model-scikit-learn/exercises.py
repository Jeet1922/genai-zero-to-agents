"""02.03 exercises: the scikit-learn fit/predict workflow. Run the checks with:

uv run pytest modules/02-ai-foundations/03-first-model-scikit-learn --target=exercises
"""

import numpy as np
from sklearn.pipeline import Pipeline


# Exercise 1 (easy)
def regression_r2(x: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    """Split 80/20 with train_test_split(random_state=seed), fit LinearRegression on the
    training part, and return R^2 on the test part as a Python float."""
    raise NotImplementedError("TODO: exercise 1")


# Exercise 2 (medium)
def priority_model() -> Pipeline:
    """Return an UNFITTED Pipeline that predicts ticket priority ("low" ... "urgent") from text:
    TfidfVectorizer (word unigrams and bigrams) followed by LogisticRegression.
    Use class_weight="balanced" so the rare "urgent" class is not ignored.
    The tests fit it on the course tickets and expect > 0.55 accuracy (priority is much
    harder to read from text than category; human labels are noisy too).
    """
    raise NotImplementedError("TODO: exercise 2")


# Exercise 3 (hard)
def predict_with_threshold(
    model: Pipeline, x: np.ndarray, threshold: float, positive: int = 0
) -> np.ndarray:
    """For a fitted binary classifier, predict `positive` when P(positive) >= threshold,
    otherwise the other class. Classes come from model.classes_ (exactly two).
    Lower thresholds catch more positives (higher recall) at the cost of more false alarms.
    Hint: model.predict_proba(x)[:, index of positive in model.classes_].
    """
    raise NotImplementedError("TODO: exercise 3")
