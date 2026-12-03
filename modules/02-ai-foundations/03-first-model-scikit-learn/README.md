# 02.03 — Your First Model with scikit-learn
> Prerequisites: [02.02](../02-how-machines-learn/README.md) | Time: 1 h | Requires: local
> Library versions: scikit-learn 1.9.1, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Use the scikit-learn workflow: split, `fit`, `predict`, score.
2. Train and interpret linear regression (a number out) and logistic regression (a class out).
3. Explain why feature scaling matters, and put it inside a `Pipeline` so it can't leak test data.
4. Turn text into features with TF-IDF and build a support-ticket router.
5. Compare every model with a trivial baseline.

## Connecting to What You Know

scikit-learn is the standard library of classic ML, built around one interface. Every model is
an **estimator** with `fit(X, y)` and `predict(X)`. Preprocessing steps are **transformers**
with `fit` and `transform`. A `Pipeline` chains them into one estimator, the same way
middleware chains handlers. Because everything shares one interface, swapping a model is a
one-line change, like swapping an implementation behind an interface.

`X` is a 2-D array (rows = examples, columns = features) and `y` is a 1-D array of labels.

## The Big Idea (Plain English)

Linear regression draws the best straight line (or flat surface) through your data points, to
predict a number. Logistic regression draws the best *boundary* between two groups and tells
you how far a new point is from it, which it turns into a probability. TF-IDF turns a paragraph
into a long list of word scores so those same models can read text.

## Where You've Seen This

Logistic regression on TF-IDF features was the workhorse of text classification for spam
filters, ticket routing, and sentiment analysis for over a decade, and it is still the baseline
any LLM-based classifier should beat. Linear models price insurance, estimate delivery times,
and forecast demand. Medical risk scores are often logistic regressions because doctors can
read the weights.

## How It Actually Works

### Linear regression

ŷ = w · x + b, with w and b chosen to minimize MSE. That's the 02.02 model; scikit-learn solves
it exactly with linear algebra instead of gradient descent. **R²** = 1 − (model's squared error /
squared error of always predicting the mean). 1.0 is perfect, 0 means no better than the mean,
and negative means worse.

### Logistic regression

z = w · x + b, then p = sigmoid(z) = 1 / (1 + e^(−z)), which squashes any number into (0, 1).
Predict class 1 when p ≥ 0.5. Training minimizes **log loss** (cross-entropy), which punishes
confident wrong answers heavily. Despite the name, it's a classifier.

### Scaling and pipelines

The 30 tumor measurements range from about 0.001 to 4,000. Unscaled, the optimizer struggles
(02.02) and regularization treats features unfairly. `StandardScaler` subtracts each feature's
mean and divides by its standard deviation. In this run, accuracy went from 0.965 to 0.982.

The scaler must learn its means **only from training data**. Putting it inside the `Pipeline`
guarantees that: `pipeline.fit(X_train)` fits the scaler on train only, and `predict(X_test)`
reuses those statistics. Scaling before splitting leaks test information into training, a
subtle and common bug.

### TF-IDF

For each term (here single words and two-word phrases):

- **TF** (term frequency): how often it appears in this ticket (with `sublinear_tf`, 1 + log(count)).
- **IDF** (inverse document frequency): log(total tickets / tickets containing the term). Rare terms get high weight and words like "the" get low weight.

Each ticket becomes a sparse vector of 854 numbers, one per term, mostly zeros. Logistic
regression then learns one weight per term per category.

```mermaid
flowchart LR
    T["'Charged twice for order HP-207604'"] --> V[TfidfVectorizer.transform]
    V --> X["sparse vector, 854 dims<br/>charged: 0.41, twice: 0.38, ..."]
    X --> LR[LogisticRegression]
    LR --> P["P(billing) = 0.93<br/>P(returns) = 0.02 ..."]
    P --> Y[billing]
```

*What to notice:* text has to become numbers before any model can use it. TF-IDF does it by
counting words; embeddings (03.02) do it by meaning.

### Baselines

| Task | Model | Baseline |
|---|---|---|
| diabetes progression | MAE 42.8 | 64.0 (always predict the mean) |
| tumor classification | 98.2% accuracy | 63.2% (always predict "benign") |
| ticket routing | 100% | 29% (always "shipping") |

The ticket router's 100% reflects templated data (see 02.01's honest note). Real tickets would
score lower.

## Code Walkthrough

- `train_test_split(..., stratify=y)` keeps the class balance equal in both parts. `random_state` makes the split reproducible.
- `reg.coef_` holds one learned weight per feature. On the diabetes data `s1` (a cholesterol-related serum measure) gets −931: large weights on correlated features are hard to interpret, which is a known limitation.
- `make_pipeline(StandardScaler(), LogisticRegression())` names its steps automatically (`"standardscaler"`, `"logisticregression"`). `named_steps` reaches inside.
- `predict_proba` returns one column per class. Column 1 is P(benign) in this dataset's encoding.
- The router prints the four highest-weight terms per category. Some (`in`, `is`, `can you`) are template artifacts, a warning sign of overfitting to the data's quirks.

## Run It

```bash
uv run python modules/02-ai-foundations/03-first-model-scikit-learn/main.py
```

Output (captured in CI):

```text
[Step 1] Regression: predict diabetes progression one year out
------------------------------------------------------------------------
  examples / features          442 / 10
  R^2 on test set              0.453  (1.0 = perfect, 0 = predicting the mean)
  mean absolute error          42.8 (target ranges 25-346)
  baseline MAE (always mean)   64.0
  largest weights              s1=-931, s5=+736, bmi=+542

[Step 2] Classification: malignant or benign tumor
------------------------------------------------------------------------
  examples / features          569 / 30
  accuracy, raw features       0.965
  accuracy, scaled pipeline    0.982
  majority-class baseline      0.632
  P(benign) for 3 test cases   [0.0, 1.0, 0.006]

[Step 3] Text classification: route support tickets
------------------------------------------------------------------------
  accuracy on 100 held-out tickets 1.000
  vocabulary size (1-2 word terms) 854
  category        highest-weight terms
  --------------  -------------------------------------------
  account         account, my account, points, rewards points
  billing         price, for order, after bought, charged
  product_defect  warranty, this, claim, warranty claim
  returns         return, refund, return window, window
  shipping        tracking, in, is, can you
  sizing          torso, wide, does, does the
    'My card shows two payments for the' billing
    'The zipper fell off after one hike' product_defect
```

## Experiment

1. Run the router on the twelve `NEW_PHRASING` messages from 02.01. Does TF-IDF + logistic regression beat Naive Bayes there?
2. Replace `LogisticRegression` with `sklearn.ensemble.RandomForestClassifier()` in the tumor pipeline. Is it better, and how much slower?
3. Fit `StandardScaler` on *all* the tumor data before splitting. Does accuracy change on this dataset? Why is it still wrong to do so?
4. Try `TfidfVectorizer(ngram_range=(1, 1))`. Which categories' top terms get worse?

## Exercises

Open `exercises.py`.

1. **Easy:** `regression_r2(x, y)`: split, fit, score.
2. **Medium:** `priority_model()`: a pipeline that predicts priority from text, with class weighting for the rare `urgent` class.
3. **Hard:** `predict_with_threshold(model, x, threshold)`: custom decision thresholds on `predict_proba`, the lever you'll use in 02.06.

```bash
uv run pytest modules/02-ai-foundations/03-first-model-scikit-learn --target=exercises
```

## Common Pitfalls

- **Preprocessing outside the pipeline.** Scalers and vectorizers fitted on all data leak test information.
- **No baseline.** 85% accuracy is bad if 90% of examples are one class.
- **Reading weights as causes.** Weights on correlated features (`s1` and `s2`) can be large and opposite-signed. They predict, they don't explain.
- **`ConvergenceWarning`.** Logistic regression stopped before converging. Scale features or raise `max_iter`.
- **Forgetting the class encoding.** In `load_breast_cancer`, 1 means benign. Check `data.target_names` before interpreting probabilities.

## Industry Reality Check

- **Established:** scikit-learn pipelines for tabular and text classification. Logistic regression with TF-IDF is still deployed widely because it's fast, cheap, and auditable.
- **Emerging:** LLM embeddings as features feeding these same classic models. That often beats TF-IDF on messy text at low cost; Module 05 shows how to produce them.
- **Likely hype:** "classic ML is obsolete." For structured data (prices, risk, forecasting), tree models and linear models still usually beat deep learning and LLMs.

## Key Takeaways

- Every scikit-learn estimator has `fit` and `predict`. Pipelines chain preprocessing and model into one estimator.
- Linear regression predicts numbers; logistic regression predicts class probabilities through a sigmoid.
- Scale features, and fit the scaler on training data only. Pipelines enforce that.
- TF-IDF turns text into weighted word counts that classic models can use.
- Always compare with a trivial baseline.

## Go Deeper

- 🛠 **scikit-learn: Getting Started**, scikit-learn documentation (Beginner). The fit/predict API, pipelines, and model evaluation in one page. [scikit-learn.org](https://scikit-learn.org/stable/getting_started.html)
- 🛠 **scikit-learn: Text feature extraction**, scikit-learn documentation (Intermediate). Bag-of-words, n-grams, and TF-IDF weighting explained in detail. [scikit-learn.org](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- 🛠 **scikit-learn: Common pitfalls and recommended practices**, scikit-learn documentation (Intermediate). Data leakage and inconsistent preprocessing, with examples. [scikit-learn.org](https://scikit-learn.org/stable/common_pitfalls.html)
- 📘 **An Introduction to Statistical Learning (with Applications in Python)**, James, Witten, Hastie, Tibshirani, Taylor (Intermediate). The standard textbook for linear and logistic regression; free PDF. [statlearning.com](https://www.statlearning.com/)

## Next

[02.04 — A Neural Network from Scratch](../04-neural-network-from-scratch/README.md)
