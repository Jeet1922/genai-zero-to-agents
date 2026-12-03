# 02.06 — Overfitting, Splits, and Evaluation Metrics
> Prerequisites: [02.05](../05-pytorch-network/README.md) | Time: 1 h | Requires: local
> Library versions: scikit-learn 1.9.1, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Recognize overfitting from the gap between training and validation scores.
2. Use train, validation, and test splits for their separate jobs, and use cross-validation for stable estimates.
3. Compute and interpret a confusion matrix, precision, recall, F1, and ROC-AUC.
4. Choose a decision threshold based on the cost of each kind of error.
5. Explain why accuracy misleads when one class is rare.

## Connecting to What You Know

Overfitting is a test suite that only checks the exact inputs the code was written against.
Everything passes, and production fails on the first new input. The cure is the same in both
worlds: evaluate on data the system never saw. The **validation set** is your staging
environment, where you tune settings and try variants. The **test set** is a final release
check you run once. If you tune against it, it becomes a second staging set and stops telling
you the truth.

## The Big Idea (Plain English)

A student who memorizes last year's exam answers scores 100% on last year's exam and fails the
real one. A student who learns the subject does well on both. To tell them apart, give them
questions they've never seen. And when one kind of mistake matters more (missing a tumor versus
an unnecessary follow-up scan), count the kinds of mistakes separately instead of just "percent
right".

## Where You've Seen This

Every LLM evaluation (06.07, Module 12) faces the same issues. Benchmarks leak into training
data, so models look better than they are (contamination). Teams tune prompts against the same
examples they report on. A RAG system's "retrieval recall" is the recall metric from this
lesson. Fraud detection, content moderation, and medical screening all choose thresholds by
trading precision against recall, because the two kinds of errors have different costs.

## How It Actually Works

### Overfitting, measured

| max_depth | train acc | validation acc | leaves |
|---|---|---|---|
| 1 | 0.921 | 0.895 | 2 |
| 3 | 0.982 | 0.877 | 8 |
| 5 | 0.994 | 0.921 | 13 |
| unlimited | 1.000 | 0.912 | 16 |

A decision tree can keep splitting until every training example sits in its own pure leaf,
reaching 100% on the training set. Validation accuracy peaks around depth 5 and doesn't follow
it up. Model **capacity** (depth, layers, parameters) must match how much data you have.

### Splits and cross-validation

```mermaid
flowchart LR
    ALL[569 examples] --> TR[train 60%: fit parameters]
    ALL --> VA[validation 20%: choose depth, threshold, prompt]
    ALL --> TE[test 20%: report once at the end]
    TR -.5-fold cross-validation.-> CV["5 rotating train/validate splits<br/>mean +/- std"]
```

*What to notice:* cross-validation reuses the training data five ways to estimate how stable a
score is. Here recall was 0.952 ± 0.030, so a single split could have said anything from 0.92
to 1.00.

**Stratify** splits on the label so rare classes appear in every part with the same share
(0.37–0.38 malignant here).

### The confusion matrix and metrics

With "malignant" as the positive class:

| | predicted benign | predicted malignant |
|---|---|---|
| actually benign | TN = 70 | FP = 2 (false alarm) |
| actually malignant | FN = 2 (missed!) | TP = 40 |

- **Precision** = TP / (TP + FP) = 40/42 = 0.952. When the model flags something, how often is it right?
- **Recall** = TP / (TP + FN) = 40/42 = 0.952. Of all real cases, how many did it catch?
- **F1** = 2·P·R / (P + R): the harmonic mean, which is high only when both are high.
- **ROC-AUC** = the probability that a random positive example scores higher than a random negative one. 0.5 is chance and 1.0 is a perfect ranking. It ignores the threshold.

### The threshold

| threshold | flagged | precision | recall |
|---|---|---|---|
| 0.9 | 37 | 1.000 | 0.881 |
| 0.5 | 42 | 0.952 | 0.952 |
| 0.2 | 51 | 0.804 | 0.976 |
| 0.05 | 60 | 0.700 | 1.000 |

The model doesn't decide; you do. For cancer screening, a missed tumor costs far more than a
follow-up scan, so a threshold of 0.05 (catch every case, accept 18 false alarms) may be right.
For auto-closing support tickets, false positives annoy customers, so you'd pick a high
threshold. Choose thresholds on the **validation** set.

### The accuracy trap

Only 7.2% of tickets are urgent. A "model" that always says "not urgent" is 92.7% accurate and
catches 0% of urgent tickets. The TF-IDF classifier is *less* accurate (88.7%) but catches 82%
of urgent tickets, at the cost of precision 0.375 (most of its alerts are false). Which is
better depends on the cost of a missed urgent ticket, and accuracy hides that question.

## Code Walkthrough

- `three_way_split()` calls `train_test_split` twice with `stratify`: 20% for test, then 25% of the remainder (20% of the total) for validation.
- The label is flipped (`1 - data.target`) so "malignant" is the positive class. Metrics like precision and recall are always about the positive class, so choose it deliberately.
- `cross_val_score(..., cv=5, scoring="recall")` runs five fits on the training data only.
- Step 5 applies thresholds to `predict_proba` output, like 02.03's exercise.
- Step 6 uses `class_weight="balanced"` so the classifier doesn't ignore the rare class.

## Run It

```bash
uv run python modules/02-ai-foundations/06-overfitting-and-evaluation/main.py
```

Output (captured in CI; trimmed):

```text
[Step 2] Overfitting: deeper trees memorize the training data
------------------------------------------------------------------------
  max_depth  train acc  validation acc  leaves
  ---------  ---------  --------------  ------
  1          0.921      0.895           2
  2          0.959      0.895           4
  3          0.982      0.877           8
  5          0.994      0.921           13
  8          1.000      0.912           16
  unlimited  1.000      0.912           16
  Train accuracy climbs to 1.000 while validation stalls: that gap is overfitting.

[Step 3] Cross-validation: a more stable estimate than one split
------------------------------------------------------------------------
  5-fold recall scores         [0.962, 1.0, 0.96, 0.92, 0.92]
  mean +/- std                 0.952 +/- 0.030

[Step 4] Metrics for the malignant class on the test set
------------------------------------------------------------------------
                      predicted benign  predicted malignant
  ------------------  ----------------  -------------------
  actually benign     70                2
  actually malignant  2                 40
  accuracy                     0.965
  precision  tp/(tp+fp)        0.952  of flagged tumors, share truly malignant
  recall     tp/(tp+fn)        0.952  of malignant tumors, share we caught
  F1 (harmonic mean)           0.952
  ROC-AUC                      0.992  (threshold-free ranking quality)
...
[Step 6] The accuracy trap: detecting rare urgent tickets
------------------------------------------------------------------------
  urgent share                 7.2%
  model                accuracy  recall (urgent)  precision (urgent)
  -------------------  --------  ---------------  ------------------
  always 'not urgent'  0.927     0.000            n/a
  TF-IDF + logistic    0.887     0.818            0.375
```

## Experiment

1. Pick the tree depth with the best *validation* accuracy, then report its *test* accuracy once. How far apart are the two?
2. Change `cv=5` to `cv=10`. Does the standard deviation shrink?
3. In step 6, remove `class_weight="balanced"`. What happens to urgent recall?
4. Run step 2 with a different `random_state` in the split. How stable is the "best depth"?

## Exercises

Open `exercises.py`.

1. **Easy:** `confusion_counts(y_true, y_pred, positive)`.
2. **Medium:** `precision_recall_f1(...)`, with 0/0 defined as 0.
3. **Hard:** `stratified_split(labels, fractions, seed)`: a reproducible three-way split that preserves class shares. You'll use this idea for RAG evaluation sets in 06.07.

```bash
uv run pytest modules/02-ai-foundations/06-overfitting-and-evaluation --target=exercises
```

## Common Pitfalls

- **Tuning on the test set.** Every decision made by looking at test results contaminates them.
- **Accuracy on imbalanced data.** Report precision and recall (or F1) for the class you care about.
- **Leakage.** Duplicates or near-duplicates across splits (the same customer's tickets in train and test) inflate scores. Split by entity when it matters.
- **One split, one number.** Small test sets give noisy estimates. Report cross-validation spread or confidence intervals.
- **The default 0.5 threshold.** It's arbitrary. Choose a threshold from the costs.

## Industry Reality Check

- **Established:** held-out evaluation, cross-validation, precision/recall, and cost-based thresholds. These are the standard tools in production ML.
- **Emerging:** evaluation of LLM systems with small, hand-labeled golden sets plus LLM-as-judge (06.07, 12.01). The same split discipline applies.
- **Likely hype:** leaderboard scores as proof of quality. Public benchmarks leak into training data and rarely match your task. Your own held-out set is the evidence that counts.

## Key Takeaways

- Overfitting is a training score far above the validation score. Match model capacity to the data.
- Train fits, validation tunes, test reports, once.
- Precision measures how many alarms are real; recall measures how many real cases you caught. F1 balances them.
- The threshold is a business decision. Set it on validation data, from error costs.
- With rare classes, accuracy can reward a model that never finds them.

## Go Deeper

- 🛠 **scikit-learn: Cross-validation**, scikit-learn documentation (Intermediate). K-fold, stratified, and grouped splitting, and why each exists. [scikit-learn.org](https://scikit-learn.org/stable/modules/cross_validation.html)
- 🛠 **Machine Learning Crash Course: Classification**, Google for Developers (Beginner). Thresholds, the confusion matrix, precision/recall, and ROC, with interactive widgets. [developers.google.com](https://developers.google.com/machine-learning/crash-course/classification)
- 📄 **The Relationship Between Precision-Recall and ROC Curves**, Davis and Goadrich, ICML 2006 (Advanced). Why precision-recall curves are more informative than ROC on imbalanced data. [biostat.wisc.edu](https://www.biostat.wisc.edu/~page/rocpr.pdf)

## Next

[03.01 — Text as Numbers: Tokenization](../../03-language-models/01-tokenization/README.md)
