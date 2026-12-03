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

Two more anchors:

- **Precision and recall are the two error budgets of an alerting system.** An on-call alert
  that fires too often (low precision) trains people to ignore it. An alert that misses outages
  (low recall) fails its purpose. Tuning a model's threshold is tuning an alert threshold.
- **Data leakage is a test that reads the production database.** If information about the answer
  reaches the model during training, the test passes for the wrong reason, like a unit test that
  passes only because it shares hidden state with the code under test.

## The Big Idea (Plain English)

A student who memorizes last year's exam answers scores 100% on last year's exam and fails the
real one. A student who learns the subject does well on both. To tell them apart, give them
questions they've never seen. And when one kind of mistake matters more (missing a tumor versus
an unnecessary follow-up scan), count the kinds of mistakes separately instead of just "percent
right".

Follow the analogy through the whole process. The teacher has a bank of past questions. She
gives most of them to the student for practice (the training set). She keeps a second batch for
mock exams, which she uses to decide how long the student should study and which study method
works (the validation set). She locks a third batch in a drawer and uses it once, for the final
grade (the test set). If she peeks at the final questions while choosing the study method, the
final grade no longer measures anything new. If she has few questions, she rotates which batch
serves as the mock exam, so one unlucky batch does not decide everything (cross-validation).

Grading also needs care. Suppose the subject is spotting forged banknotes and only 1 note in 20
is forged. A student who answers "genuine" every time scores 95% and never catches a forgery.
So the teacher counts four outcomes separately: forgeries caught, forgeries missed, genuine notes
wrongly flagged, and genuine notes correctly passed. From those she can ask two different
questions: "of the notes you flagged, how many were forged?" and "of the forged notes, how many
did you flag?".

Where the analogy breaks down: a student can explain their reasoning, and a teacher can see
memorization by talking to them. A model can only be judged by its scores on held-out data, so
the split discipline is the only evidence you have. Also, a model's "confidence" is a number you
can move a threshold over, which gives you a dial between catching more and flagging less that
no exam has.

## Where You've Seen This

Every LLM evaluation (06.07, Module 12) faces the same issues. Benchmarks leak into training
data, so models look better than they are (contamination). Teams tune prompts against the same
examples they report on. A RAG system's "retrieval recall" is the recall metric from this
lesson. Fraud detection, content moderation, and medical screening all choose thresholds by
trading precision against recall, because the two kinds of errors have different costs.

## How It Actually Works

### The problem

A model's score on its own training data says almost nothing about how it will do on new data.
Step 2 of the run shows it: a decision tree with unlimited depth scores 1.000 on the training set
and 0.912 on the validation set. If you had looked only at training accuracy you would ship a
model you believed was perfect.

Even an honest held-out score can mislead in two more ways. First, a single split is one random
draw, and on about a hundred examples the score moves noticeably from one draw to the next.
Second, "accuracy" can be high for a model that is useless for the job: in step 6, a "model"
that always says "not urgent" is 0.927 accurate and catches no urgent tickets at all. This lesson
covers the three tools that fix these problems: proper splits, cross-validation, and metrics that
count each kind of error.

### Intuition, built step by step

1. **Training error is optimistic.** The model chose its parameters to fit these exact examples,
   including their noise.
2. **Held-out error is honest**, as long as nothing about the held-out data influenced any
   decision.
3. **Every decision is a fit.** Choosing a tree depth, a threshold, or a prompt by looking at
   scores is training too, just at a higher level. So you need one held-out set for those
   decisions (validation) and another that no decision touched (test).
4. **One split is noisy**, so rotate the held-out part (cross-validation) and look at the spread.
5. **Count errors by kind.** A confusion matrix separates false alarms from misses.
6. **Turn the counts into rates** that answer specific questions: precision, recall, F1.
7. **The threshold sets the trade-off** between those rates, and ROC-AUC measures ranking quality
   across all thresholds at once.

### Bias, variance, and overfitting, measured

Two different things can make a model wrong on new data:

- **Bias**: the model is too simple to represent the real pattern, so it is wrong in the same way
  whatever training sample it sees. A depth-1 tree (one question) cannot capture a pattern that
  needs several. This is **underfitting**: training and validation scores are both mediocre.
- **Variance**: the model is so flexible that it fits the noise of its particular training
  sample. Train it on a slightly different sample and you get a noticeably different model. This
  is **overfitting**: training score high, validation score clearly lower.

**Capacity** is how flexible a model is: tree depth, number of layers or parameters, the C in
02.03. More capacity lowers bias and raises variance. The goal is the capacity where validation
error is lowest.

| max_depth | train acc | validation acc | leaves |
|---|---|---|---|
| 1 | 0.921 | 0.895 | 2 |
| 3 | 0.982 | 0.877 | 8 |
| 5 | 0.994 | 0.921 | 13 |
| unlimited | 1.000 | 0.912 | 16 |

A decision tree can keep splitting until every training example sits in its own pure leaf,
reaching 100% on the training set. Validation accuracy peaks around depth 5 and doesn't follow
it up. Model **capacity** (depth, layers, parameters) must match how much data you have.

```mermaid
flowchart LR
    LOW["low capacity<br/>depth 1"] --> MID["matched capacity<br/>depth 5"] --> HIGH["high capacity<br/>unlimited depth"]
    LOW -.- U["high bias: underfits<br/>train 0.921, val 0.895"]
    MID -.- G["best validation<br/>train 0.994, val 0.921"]
    HIGH -.- O["high variance: overfits<br/>train 1.000, val 0.912"]
```

*What to notice:* training accuracy rises steadily with capacity, but validation accuracy peaks in
the middle.

Note also that validation accuracy is not smooth: depth 3 scored 0.877, lower than depth 1. With
about 114 validation examples (20% of 569), one example is worth 1/114 ≈ 0.009 of accuracy, so the gap between depth
3 and depth 5 is only about five examples. That noise is the reason for cross-validation.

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

**k-fold cross-validation** works like this:

1. Shuffle the data (stratified, for classification) and cut it into k equal parts (**folds**).
2. For each i from 1 to k: train a fresh model on the other k − 1 folds and score it on fold i.
3. Report the mean and the standard deviation of the k scores.

With 10 examples and k = 5, each fold has 2 examples. Round 1 trains on examples 3–10 and scores
on 1–2; round 2 trains on 1–2 and 5–10 and scores on 3–4; and so on. Every example is scored
exactly once, by a model that never saw it.

For step 3, the five recall scores are 0.962, 1.0, 0.96, 0.92, and 0.92. Their mean is
4.762 / 5 = 0.952, and their standard deviation (the typical distance from the mean) is 0.030.
Each validation fold holds roughly 25 malignant tumors, so one more or one fewer miss moves a
fold's recall by about 1/25 = 0.04. That is the size of the spread you see.

`cross_val_score` runs on the **training** split only, so the test set stays untouched. The cost
is k model fits instead of one, which is cheap here and expensive for large neural networks. That
is why deep learning usually relies on one fixed validation set instead.

### The confusion matrix and metrics

A **confusion matrix** counts predictions by (actual class, predicted class). With one class
chosen as **positive** (the thing you are trying to detect), the four cells are:

- **TP** (true positive): positive, predicted positive. A caught case.
- **FP** (false positive): negative, predicted positive. A false alarm.
- **FN** (false negative): positive, predicted negative. A miss.
- **TN** (true negative): negative, predicted negative. A correct pass.

The metrics, each answering one question:

- **Accuracy** = (TP + TN) / total. What share of all predictions were right?
- **Precision** = TP / (TP + FP). When the model flags something, how often is it right?
- **Recall** = TP / (TP + FN), also called sensitivity or true positive rate. Of all real cases,
  how many did it catch?
- **False positive rate** (FPR) = FP / (FP + TN). Of all negatives, how many were wrongly flagged?
- **F1** = 2·P·R / (P + R), where P is precision and R is recall: the **harmonic mean**, which is
  high only when both are high. If either is 0, F1 is 0.

#### Worked example: 10 predictions

Four examples are actually positive and six negative. The model flags five of them.

| example | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| actual | + | + | + | + | − | − | − | − | − | − |
| predicted | + | + | + | − | + | + | − | − | − | − |
| outcome | TP | TP | TP | FN | FP | FP | TN | TN | TN | TN |

| | predicted − | predicted + |
|---|---|---|
| actually − | TN = 4 | FP = 2 |
| actually + | FN = 1 | TP = 3 |

- Accuracy = (3 + 4) / 10 = 0.70
- Precision = 3 / (3 + 2) = 0.60
- Recall = 3 / (3 + 1) = 0.75
- FPR = 2 / (2 + 4) = 0.333
- F1 = 2 × 0.60 × 0.75 / (0.60 + 0.75) = 0.90 / 1.35 = 0.667

The plain average of precision and recall would be 0.675; the harmonic mean, 0.667, is pulled
toward the lower of the two. With precision 1.0 and recall 0.1, the average is 0.55 but F1 is
only 0.18, which better reflects a model that misses 90% of cases.

#### The tumor model on the test set

With "malignant" as the positive class:

| | predicted benign | predicted malignant |
|---|---|---|
| actually benign | TN = 70 | FP = 2 (false alarm) |
| actually malignant | FN = 2 (missed!) | TP = 40 |

- **Accuracy** = (70 + 40) / 114 = 0.965.
- **Precision** = TP / (TP + FP) = 40/42 = 0.952.
- **Recall** = TP / (TP + FN) = 40/42 = 0.952.
- **F1** = 0.952, because precision and recall are equal.

### ROC curve and AUC

A model like logistic regression outputs a score (a probability), and a threshold turns it into
a yes/no. Each threshold gives one (FPR, recall) pair. The **ROC curve** (receiver operating
characteristic) plots recall (true positive rate) against FPR for every possible threshold.
**ROC-AUC** is the area under that curve: 1.0 for a perfect ranking, 0.5 for random scores. It
equals the probability that a randomly chosen positive example gets a higher score than a
randomly chosen negative one. It ignores the threshold, so it measures ranking quality only.

#### Worked example: 5 scores

| example | A | B | C | D | E |
|---|---|---|---|---|---|
| score | 0.9 | 0.8 | 0.7 | 0.4 | 0.2 |
| actual | + | − | + | − | − |

Two positives and three negatives. Lower the threshold one score at a time; "flag if score ≥
threshold":

| threshold | flagged | TP | FP | recall = TP/2 | FPR = FP/3 |
|---|---|---|---|---|---|
| above 0.9 | none | 0 | 0 | 0 | 0 |
| 0.9 | A | 1 | 0 | 0.5 | 0 |
| 0.8 | A, B | 1 | 1 | 0.5 | 0.333 |
| 0.7 | A, B, C | 2 | 1 | 1.0 | 0.333 |
| 0.4 | A–D | 2 | 2 | 1.0 | 0.667 |
| 0.2 | all | 2 | 3 | 1.0 | 1.0 |

The curve goes up to recall 0.5 at FPR 0, runs flat at 0.5 until FPR 0.333, jumps to 1.0, then
runs flat at 1.0 to FPR 1.0. The area is 0.333 × 0.5 + 0.667 × 1.0 = 0.167 + 0.667 = 0.833.

The pair-counting definition gives the same answer. There are 2 × 3 = 6 (positive, negative)
pairs. A beats B, D, and E (3 pairs). C beats D and E but not B (2 pairs). 5 / 6 = 0.833.

The tumor model's ROC-AUC is 0.992: in 99.2% of (malignant, benign) pairs it scores the
malignant tumor higher.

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

A simple way to choose: assign a cost to each error (say a miss costs 50 and a false alarm costs
1), compute total cost = 50 × FN + 1 × FP at each candidate threshold on validation data, and pick
the cheapest.

### The accuracy trap and class imbalance

**Class imbalance** means one class is much rarer than the other. Only 7.2% of tickets are
urgent. A "model" that always says "not urgent" is 92.7% accurate and catches 0% of urgent
tickets. The TF-IDF classifier is *less* accurate (88.7%) but catches 82% of urgent tickets, at
the cost of precision 0.375 (most of its alerts are false). Which is better depends on the cost
of a missed urgent ticket, and accuracy hides that question.

Why is precision so low even when recall is good? Base rates. Take 10,000 tickets at a 7.2%
urgent share: 720 urgent and 9,280 not. A model with 90% recall and a 10% false positive rate
flags 0.9 × 720 = 648 urgent tickets and 0.1 × 9,280 = 928 normal ones. Precision is
648 / (648 + 928) = 0.411. The rare class is swamped by false alarms from the large class, even
though the model looks decent on both rates.

Tools for imbalanced data:

- **Class weights.** `class_weight="balanced"` multiplies each example's loss by
  n / (k × n_c), where n is the number of examples, k the number of classes, and n_c the count of
  the example's class. At a 7.2% share that is 1 / (2 × 0.072) = 6.94 for urgent and
  1 / (2 × 0.928) = 0.54 for the rest, so missing an urgent ticket costs about 13 times as much
  during training.
- **Resampling**: duplicate rare examples or drop common ones in the training set (never in the
  test set).
- **Threshold tuning**: lower the threshold for the rare class.
- **The right metric**: recall, precision, and F1 for the rare class, or the area under the
  precision-recall curve, which reacts to false alarms more than ROC-AUC does when negatives are
  plentiful.

### Data leakage

**Data leakage** is any path by which information about the evaluation data, or about the
answer, reaches training. It makes offline scores better than production will ever be. Common
forms:

- **Preprocessing on all data**: fitting a scaler or TF-IDF vectorizer before splitting (02.03).
- **Duplicates across splits**: the same ticket, or a near-copy, in both train and test.
- **Group leakage**: the same customer, patient, or document appears in both splits, and the
  model learns the entity instead of the pattern. Split by entity (`GroupKFold`).
- **Time leakage**: a random split on time-ordered data lets the model train on the future and be
  tested on the past. Split by time instead.
- **Target leakage**: a feature that is only known after the outcome, such as a "refund_issued"
  column when predicting returns. Scores look superb and the feature does not exist at
  prediction time.
- **Tuning on the test set**: every choice made by looking at test results leaks a little of it.

How to spot leakage: a score that is suspiciously high, a single feature with enormous weight, or
a large drop between offline evaluation and production.

### Why it is designed this way

- **Three splits, not two**: with only train and test, every tuning decision would be made on
  test, and the final number would be optimistic. The separate validation set absorbs that bias.
- **Cross-validation instead of one validation split** when data is small: it uses every example
  for both training and scoring, and it reports a spread, not just a point.
- **Precision and recall instead of accuracy**: they ask about the positive class specifically,
  which is usually the class the business cares about.
- **ROC-AUC alongside thresholded metrics**: AUC compares models before anyone chooses a
  threshold; precision and recall describe the model you will actually deploy.
- **Stratification**: with rare classes, an unstratified split can leave a fold with almost no
  positives, making its recall meaningless.

### Variants and related ideas

- **Stratified, grouped, and time-series splits** (`StratifiedKFold`, `GroupKFold`,
  `TimeSeriesSplit`) for different data shapes.
- **Nested cross-validation**: an outer loop for scoring and an inner loop for tuning, when you
  must both tune and report on small data.
- **Early stopping**: stop training a neural network when validation loss stops improving (the
  02.04 gap).
- **Precision@k and recall@k**: the same metrics applied to the top k results of a search, used
  for RAG retrieval in 06.07.
- **Calibration**: whether a predicted 0.8 really means "right 80% of the time".
- **Confidence intervals** via bootstrapping: resample the test set many times to see how much the
  score could move.
- **Regression metrics** (MAE, R² from 02.03) follow the same split rules.

### Failure modes and limits

- **Small test sets**: 114 examples means one example is about 0.9% of accuracy. Differences of a
  point or two between models may be noise.
- **Distribution shift**: a held-out set drawn from the same data as training says nothing about
  next year's data or a new customer segment. Monitor in production too.
- **Reusing the validation set too often**: after hundreds of tuning rounds, the validation score
  is optimistic as well. Keep the test set for the end.
- **Metric mismatch**: optimizing F1 when the business cost is heavily asymmetric picks the wrong
  threshold. Derive the metric from the costs.
- **AUC hides the operating point**: two models with the same AUC can behave very differently at
  the threshold you actually use.
- **Leakage is silent**: no error message tells you. Only careful split design and suspicion of
  great results catch it.

### Check your understanding

1. A model scores 0.99 on training data and 0.75 on validation. Another scores 0.78 on both.
   Which has the bias problem and which the variance problem?

   <details><summary>Answer</summary>

   The first overfits: high variance, shown by the large train-validation gap. The second
   underfits: high bias, shown by mediocre scores on both. Reduce capacity or add data for the
   first; add capacity or better features for the second.

   </details>

2. A classifier has TP = 8, FP = 12, FN = 2, TN = 78. Compute precision, recall, and F1.

   <details><summary>Answer</summary>

   Precision = 8 / 20 = 0.40. Recall = 8 / 10 = 0.80. F1 = 2 × 0.40 × 0.80 / 1.20 = 0.533.
   Accuracy is 86 / 100 = 0.86, which hides that 60% of the alerts are false.

   </details>

3. Scores and labels: 0.8 (+), 0.6 (−), 0.3 (+), 0.1 (−). What is the ROC-AUC?

   <details><summary>Answer</summary>

   Four (positive, negative) pairs. 0.8 beats 0.6 and 0.1 (2 pairs); 0.3 beats 0.1 but not 0.6 (1
   pair). AUC = 3 / 4 = 0.75.

   </details>

4. You fit a TF-IDF vectorizer on all 500 tickets, then run 5-fold cross-validation on a logistic
   regression. Why is the cross-validation score optimistic, and how do you fix it?

   <details><summary>Answer</summary>

   The vocabulary and IDF weights were computed with the validation folds included, so each fold's
   model benefits from information about its own validation data. Put the vectorizer and model in
   one `Pipeline` and cross-validate the pipeline, so the vectorizer is re-fitted on the training
   folds each time.

   </details>

5. Why should you choose the decision threshold on the validation set rather than the test set?

   <details><summary>Answer</summary>

   Choosing a threshold is a fitting decision. If you pick it by looking at test results, the test
   score is tuned to that particular sample and no longer estimates performance on unseen data.

   </details>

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
- **Random splits on time-ordered data.** Training on next month to predict last month inflates scores. Split by date.
- **The wrong positive class.** Precision and recall describe whichever class is labelled 1. In `load_breast_cancer` that is benign unless you flip it, as `main()` does.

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
