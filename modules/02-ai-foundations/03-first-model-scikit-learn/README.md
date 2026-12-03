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

Two more anchors help:

- **`fit` is a build step; `predict` is the runtime.** `fit` reads training data and writes
  state onto the object (learned weights, a scaler's means, a vectorizer's vocabulary). By
  convention, scikit-learn names that learned state with a trailing underscore: `coef_`,
  `mean_`, `vocabulary_`. `predict` and `transform` only read that state, like a compiled
  artifact that is deployed and then used read-only.
- **A fitted transformer is a frozen config.** A scaler fitted on training data is like a
  config file generated in CI: you ship the same file to every environment. Re-fitting it on
  test data would be like regenerating the config in production from production traffic, which
  silently changes behavior and hides bugs.

## The Big Idea (Plain English)

Imagine you run a moving company and want to quote prices. You look at past jobs and plot
"distance driven" against "final bill". The dots roughly follow a rising trend. You lay a ruler
across the plot so it passes as close as possible to all the dots, then read new quotes off the
ruler. That ruler is **linear regression**: the best straight line through the data. With more
inputs (distance, weight, floors), the ruler becomes a flat sheet in more dimensions, but the
idea is the same.

Now change the question from "how much?" to "will this customer cancel, yes or no?". You plot
past customers and colour the dots: cancelled or not. Instead of a ruler *through* the dots,
you want a fence *between* the two colours. **Logistic regression** places that fence. For a new
customer it measures how far, and on which side of the fence, they fall. Far on the "cancel"
side means "almost certainly cancels"; right on the fence means "50/50". A squashing function
turns that distance into a probability between 0 and 1.

Text needs one more step, because you cannot plot a paragraph. **TF-IDF** turns each ticket
into a long list of scores, one per word in the vocabulary. A word scores high if it appears in
this ticket and is rare across all tickets ("refund"), and low if every ticket has it ("the").
Once each ticket is a list of numbers, the same fence-placing model can sort tickets into
categories.

Where the analogy breaks down: a ruler on paper is placed by eye, and "close to the dots" is
vague. The model uses an exact definition of "close" (squared error, or log loss for the fence)
and computes the best placement with a formula or an optimizer. The real "plot" also has
hundreds of dimensions (854 for the ticket router), which nobody can picture. And the fence is
always straight (flat): if the two groups are separated by a curve, a linear model cannot follow
it unless you add features that bend the space.

## Where You've Seen This

Logistic regression on TF-IDF features was the workhorse of text classification for spam
filters, ticket routing, and sentiment analysis for over a decade, and it is still the baseline
any LLM-based classifier should beat. Linear models price insurance, estimate delivery times,
and forecast demand. Medical risk scores are often logistic regressions because doctors can
read the weights.

## How It Actually Works

### The problem

In 02.02 you trained a model with hand-written gradient descent: choose a learning rate, loop
thousands of times, watch the loss. That works, but every new problem raises the same questions
again. How do I split the data? How do I scale the inputs? How do I turn text into numbers? How
do I know the result is any good? Without a standard toolkit, each project re-invents these
steps, and the re-invented versions contain the same bugs: test data leaking into training,
features on wildly different scales, and no baseline to compare against.

A concrete example: the tumor dataset has 30 measurements per tumor, ranging from about 0.001 to
4,000. Feed those raw numbers to logistic regression and the model reaches 0.965 accuracy on the
test set. Standardize the inputs first and it reaches 0.982. Same data, same model; only the
preprocessing changed. Getting such details right, every time, is what scikit-learn's common
interface and `Pipeline` are for.

### Intuition, built step by step

1. **Start from 02.02.** A model is a function with adjustable numbers (**parameters**). A
   **loss** measures how wrong it is. Training searches for the parameters with the lowest loss.
2. **Linear regression** uses the simplest useful function: multiply each feature by a weight,
   add them up, add a constant. Its loss (mean squared error) is a smooth bowl with one bottom,
   so the best weights can be found directly with algebra instead of a loop.
3. **Logistic regression** keeps the same weighted sum but passes it through a squashing
   function so the output is a probability. The loss changes to one that suits probabilities
   (log loss). There is no closed-form answer any more, so scikit-learn runs an optimizer.
4. **Regularization** adds a small penalty for large weights, so the model prefers simple
   explanations and does not chase noise.
5. **Scaling** puts every feature on the same scale so the optimizer and the penalty treat
   features fairly.
6. **TF-IDF** turns text into a vector of numbers so steps 3–5 apply to tickets.
7. **A baseline** tells you whether any of it beat a model that does no thinking at all.

The rest of this section makes each step precise and then works it by hand.

### Precise definitions

#### Linear regression

ŷ = w₁x₁ + w₂x₂ + … + w_d x_d + b = w · x + b

- **x** is one example's feature vector, with d numbers (d = 10 for the diabetes data).
- **w** is the weight vector, also d numbers; wⱼ says how much the prediction moves when
  feature j goes up by 1 unit. Its unit is "target units per feature unit".
- **b** is the **intercept** (bias): the prediction when every feature is 0.
- **ŷ** ("y-hat") is the predicted number; **y** is the true number.

Training minimizes the sum of squared errors over the n training examples:
SSE = Σᵢ (yᵢ − ŷᵢ)². For a single feature the minimizer has a short closed form:

- w = Σᵢ (xᵢ − x̄)(yᵢ − ȳ) / Σᵢ (xᵢ − x̄)², where x̄ and ȳ are the means of x and y.
  The top measures how x and y move together; the bottom measures how much x varies by itself.
- b = ȳ − w·x̄, which forces the line through the point (x̄, ȳ).

With many features the same idea is the matrix formula w = (XᵀX)⁻¹Xᵀy, where X is the n × d
feature matrix and Xᵀ its transpose. `LinearRegression` solves this least-squares problem with a
numerically safer linear-algebra routine rather than an explicit inverse. No learning rate, no
epochs.

**R²** (coefficient of determination) scores a regression:

R² = 1 − SS_res / SS_tot

- **SS_res** = Σ (yᵢ − ŷᵢ)²: the model's squared error.
- **SS_tot** = Σ (yᵢ − ȳ)²: the squared error of a "model" that always predicts the mean ȳ.

R² = 1 means perfect predictions; 0 means no better than the mean; negative means worse than the
mean (possible on test data). Read R² as "the share of the variation in y that the model
explains". The diabetes model's test R² of 0.453 means it explains a bit under half.

#### Logistic regression

z = w · x + b,  p = σ(z) = 1 / (1 + e^(−z))

- **z** is the **logit** or score: the signed distance-like quantity from the fence. Any real
  number.
- **σ** ("sigma") is the **sigmoid**: σ(0) = 0.5, large positive z gives p near 1, large
  negative z gives p near 0. The fence is the set of points where z = 0.
- **p** is the predicted probability of class 1. `predict` returns class 1 when p ≥ 0.5, which is
  the same as z ≥ 0.

Training minimizes **log loss** (also called **binary cross-entropy**), averaged over examples:

log loss = −(1/n) Σᵢ [ yᵢ·ln(pᵢ) + (1 − yᵢ)·ln(1 − pᵢ) ]

Here yᵢ is 0 or 1, so exactly one term survives per example: −ln(p) if the true class is 1, and
−ln(1 − p) if it is 0. In words: the loss is "minus the log of the probability the model gave to
the right answer". A confident right answer costs almost nothing; a confident wrong answer costs
a lot. The gradient for one example is (p − y)·x for w and (p − y) for b: the error times the
input, the same shape as linear regression's gradient in 02.02.

For more than two classes (the six ticket categories), scikit-learn uses **multinomial logistic
regression**: one weight vector per class, giving one score per class, and a **softmax** turns
the scores into probabilities that sum to 1. You will implement softmax in 02.04's exercises.

#### Regularization and C

scikit-learn's `LogisticRegression` does not minimize the plain log loss. By default it
minimizes

objective = ½·Σⱼ wⱼ² + C · Σᵢ loss(yᵢ, pᵢ)

- **½·Σⱼ wⱼ²** is the **L2 penalty**: half the sum of squared weights. It grows when weights
  grow. The intercept is not penalized.
- **C** (default 1.0) sets how much the data loss counts relative to the penalty. Large C means
  "trust the data, weak penalty"; small C means "strong penalty, keep weights small". C is the
  inverse of what many texts call the regularization strength λ (lambda).

Why bother? If the training data can be separated perfectly, log loss keeps falling as the
weights grow, forever: the model becomes infinitely confident. The penalty stops that. This is
the first example of **regularization**: any technique that trades a little training accuracy
for better behavior on new data. 02.06 covers why that trade is worth making.

`LinearRegression` has no penalty. Its regularized versions are `Ridge` (L2) and `Lasso` (L1, the
sum of absolute weights, which pushes some weights to exactly 0).

#### Standardization

**Standardization** rewrites each feature as x′ = (x − μ) / s.

- **μ** ("mu") is the feature's mean on the training set.
- **s** is its standard deviation on the training set (`StandardScaler` uses the population
  formula, dividing by n).
- **x′** is "how many standard deviations above or below average this value is". Unitless.

After standardization every feature has mean 0 and standard deviation 1 on the training data.

#### TF-IDF

For term t in document d, out of n documents:

tfidf(t, d) = tf(t, d) × idf(t)

- **tf(t, d)** (**term frequency**) is the number of times t appears in d. With
  `sublinear_tf=True` (as in `ticket_router()`) it becomes 1 + ln(count), so the 10th repeat of a
  word adds far less than the 2nd.
- **idf(t)** (**inverse document frequency**) is scikit-learn's smoothed version
  idf(t) = ln((1 + n) / (1 + df(t))) + 1, where **df(t)** is the number of documents containing t.
  The "+1" terms avoid division by zero and keep a word that appears everywhere at weight 1
  instead of 0.
- Finally each document vector is divided by its length (L2 norm: the square root of the sum of
  squared entries), so long and short tickets are comparable.

A **term** here is a single word or a two-word phrase (an **n-gram** with n = 1 or 2, from
`ngram_range=(1, 2)`). `min_df=2` drops terms that appear in fewer than 2 training tickets.
Each ticket becomes a **sparse vector**: 854 numbers, almost all zero, stored as only the
non-zero entries, like a sparse index.

```mermaid
flowchart LR
    T["'Charged twice for order HP-207604'"] --> V[TfidfVectorizer.transform]
    V --> X["sparse vector, 854 dims<br/>non-zero only for terms in the ticket"]
    X --> LR[LogisticRegression]
    LR --> P["one probability per category<br/>summing to 1"]
    P --> Y[highest-probability category]
```

*What to notice:* text has to become numbers before any model can use it. TF-IDF does it by
counting words; embeddings (03.02) do it by meaning.

### Worked examples by hand

Every number below can be checked with a calculator.

#### Fit a line to three points

Points (x, y): (1, 2), (2, 3), (3, 5). Means: x̄ = 2, ȳ = 10/3 ≈ 3.333.

| x | y | x − x̄ | y − ȳ | (x − x̄)(y − ȳ) | (x − x̄)² |
|---|---|---|---|---|---|
| 1 | 2 | −1 | −1.333 | 1.333 | 1 |
| 2 | 3 | 0 | −0.333 | 0 | 0 |
| 3 | 5 | 1 | 1.667 | 1.667 | 1 |
| | | | **sum** | **3.0** | **2** |

- w = 3.0 / 2 = 1.5
- b = ȳ − w·x̄ = 3.333 − 1.5 × 2 = 0.333
- The fitted line is ŷ = 1.5x + 0.333.

No iteration was needed: this is the exact minimum of the squared error.

#### R² for that line

| x | y | ŷ | y − ŷ | (y − ŷ)² | (y − ȳ)² |
|---|---|---|---|---|---|
| 1 | 2 | 1.833 | 0.167 | 0.028 | 1.778 |
| 2 | 3 | 3.333 | −0.333 | 0.111 | 0.111 |
| 3 | 5 | 4.833 | 0.167 | 0.028 | 2.778 |
| | | | **sum** | **0.167** | **4.667** |

R² = 1 − 0.167 / 4.667 = 0.964. The line explains about 96% of the variation. The mean absolute
error is (0.167 + 0.333 + 0.167) / 3 = 0.222, against 1.111 for always predicting ȳ, the same kind
of comparison step 1 prints (42.8 vs. the baseline 64.0).

#### A logistic regression probability and its log loss

One feature, weights w = 2 and b = −1. Two training examples:

| example | x | true y | z = 2x − 1 | p = σ(z) | loss term |
|---|---|---|---|---|---|
| A | 1.0 | 1 | 1.0 | 1 / (1 + e^(−1)) = 0.731 | −ln(0.731) = 0.313 |
| B | 1.5 | 0 | 2.0 | 1 / (1 + e^(−2)) = 0.881 | −ln(1 − 0.881) = 2.127 |

Mean log loss = (0.313 + 2.127) / 2 = 1.220.

Example A is right and moderately confident, so it costs little. Example B is wrong and confident
(it says 88% for class 1 when the truth is 0), so it costs about seven times as much. The
gradients show where training will push: (p − y)·x is (0.731 − 1) × 1 = −0.269 for A and
(0.881 − 0) × 1.5 = 1.321 for B. B dominates, so the next update lowers w.

#### What C does, with numbers

Take only example A (x = 1, y = 1) and drop b. The data loss is −ln σ(w) = ln(1 + e^(−w)):

| w | data loss | ½w² penalty |
|---|---|---|
| 1 | 0.3133 | 0.5 |
| 2 | 0.1269 | 2.0 |
| 4 | 0.0181 | 8.0 |
| 8 | 0.0003 | 32.0 |

The data loss alone keeps shrinking as w grows, so without a penalty w would grow without limit.
Minimizing ½w² + C·ln(1 + e^(−w)) gives a finite answer that depends on C:

| C | best w | p for example A |
|---|---|---|
| 0.1 | 0.049 | 0.512 |
| 1 | 0.401 | 0.599 |
| 10 | 1.634 | 0.837 |
| 100 | 3.359 | 0.966 |

Small C keeps the model humble; large C lets it become confident. You tune C on validation data
(02.06), like any other setting.

#### Standardization, and why the penalty needs it

Feature values on the training set: 10, 20, 30. μ = 20 and s = √(((−10)² + 0² + 10²) / 3) =
√66.67 = 8.165. Standardized: −10/8.165 = −1.225, 0, and +1.225.

Now picture two tumor features: one measured in thousands (standard deviation about 1,000) and
one in thousandths (standard deviation about 0.001). To move z by 1 for a one-standard-deviation
change, the first needs a weight of 0.001 and the second a weight of 1,000. The L2 penalty
charges ½ × 0.001² = 0.0000005 for the first and ½ × 1,000² = 500,000 for the second. The penalty
would effectively forbid the model from using the small-scale feature, whatever its value for
prediction. After standardization both features need a weight of about 1, and the penalty is
fair. The optimizer also benefits: as 02.02 showed, one learning rate cannot suit gradients of
wildly different sizes.

#### TF-IDF for three tiny documents

Documents: d1 = "refund my order", d2 = "track my order", d3 = "refund refund please". n = 3.

| term | df | idf = ln(4 / (1 + df)) + 1 |
|---|---|---|
| my | 2 | ln(4/3) + 1 = 1.288 |
| order | 2 | 1.288 |
| refund | 2 | 1.288 |
| track | 1 | ln(4/2) + 1 = 1.693 |
| please | 1 | 1.693 |

A term present in all three documents would get ln(4/4) + 1 = 1.0, the lowest possible weight.

For d3 with raw counts: refund has tf = 2, so 2 × 1.288 = 2.575; please has 1 × 1.693 = 1.693. The
length is √(2.575² + 1.693²) = 3.082, so the normalized entries are refund 0.836 and please
0.549. With `sublinear_tf=True`, refund's tf becomes 1 + ln 2 = 1.693, giving 1.693 × 1.288 =
2.180, length 2.761, and normalized entries refund 0.790 and please 0.613. The repeat still counts,
but less.

For d2: my 1.288, order 1.288, track 1.693, length 2.487, normalized 0.518, 0.518, 0.681. "track"
carries the most weight because it is the rarest word in the ticket, which is exactly what a
router wants: the distinctive word decides the category.

### Baselines

A **baseline** is the score of a model that uses no features at all: always predict the mean
(regression) or always predict the most common class (classification). It is the "does it beat
doing nothing?" check, like comparing a cache's hit rate against no cache.

| Task | Model | Baseline |
|---|---|---|
| diabetes progression | MAE 42.8 | 64.0 (always predict the mean) |
| tumor classification | 98.2% accuracy | 63.2% (always predict "benign") |
| ticket routing | 100% | 29% (always "shipping") |

The ticket router's 100% reflects templated data (see 02.01's honest note). Real tickets would
score lower.

### The pipeline as a guard against leakage

```mermaid
sequenceDiagram
    participant Train as training data
    participant P as Pipeline
    participant S as StandardScaler
    participant M as LogisticRegression
    participant Test as test data
    Train->>P: fit(x_train, y_train)
    P->>S: fit_transform(x_train): learn mean_, scale_
    S->>M: fit(scaled x_train, y_train): learn coef_
    Test->>P: predict(x_test)
    P->>S: transform(x_test) with the TRAINING mean_ and scale_
    S->>M: predict(scaled x_test)
```

*What to notice:* the scaler is fitted once, on training data only; at prediction time it only
applies stored numbers.

The scaler must learn its means **only from training data**. If you scale before splitting, the
training features are shifted using statistics that include the test rows. That is **data
leakage**: information from the evaluation data reaching the training process, which makes test
scores look better than production will be. On this dataset the effect may be small, but with
vectorizers it can be large: fitting TF-IDF on all tickets gives the model IDF weights for words
that appear only in the test set.

### Why it is designed this way

- **One interface for everything.** Every estimator exposes `fit`/`predict` and every
  transformer `fit`/`transform`. That makes `Pipeline`, cross-validation, and grid search generic
  code that works with any model, the same benefit you get from coding to an interface.
- **Closed form for linear regression, optimizer for logistic.** Least squares has an exact
  answer, so iterating would only add error and tuning. Log loss has no closed form, so
  `LogisticRegression` uses a quasi-Newton optimizer (L-BFGS by default) that uses curvature
  information and needs no learning rate. That is why you never set one here, unlike 02.02.
- **Log loss rather than squared error for classification.** Squared error on a probability caps
  the penalty for a confident wrong answer at 1, and combined with the sigmoid its loss surface
  has flat regions where gradients nearly vanish. Log loss grows without bound as the probability
  of the right answer goes to 0, and its gradient stays the simple (p − y)·x.
- **Regularized by default.** Text features often separate training data perfectly, which would
  send weights to infinity. A default penalty keeps results stable without the user having to
  know about the problem.
- **TF-IDF rather than raw counts.** Raw counts let filler words dominate. Inverse document
  frequency down-weights them automatically, without a hand-written stop-word list.

### Variants and related ideas

- **Ridge and Lasso**: linear regression with L2 or L1 penalties. Lasso doubles as feature
  selection because it zeroes weights.
- **Polynomial and interaction features**: add x², x₁·x₂, and so on, so a linear model can fit
  curves. The model stays linear in its weights.
- **Linear support vector machines** (`LinearSVC`): another fence-placing model with a different
  loss. Similar accuracy on text, but no calibrated probabilities.
- **Naive Bayes** (02.01): counts words per class instead of learning weights. Faster to train,
  usually a little less accurate.
- **Tree ensembles** (random forests, gradient boosting): the usual winners on tabular data; you
  will try one in the experiments.
- **Embeddings** (Module 05): dense vectors from a neural model that replace TF-IDF and capture
  meaning, so "two payments" and "charged twice" look alike.
- **Decision thresholds** other than 0.5 (02.06), which you will practise in exercise 3.

### Failure modes and limits

- **Curved relationships.** A straight line cannot fit a U-shape. Spot it by plotting residuals
  (y − ŷ) against a feature: a pattern instead of random scatter means the model is too simple.
- **Correlated features.** When two features carry the same information (`s1` and `s2`), many
  weight combinations fit equally well, so individual weights become large, opposite-signed, and
  unstable. Predictions stay fine; interpretation does not.
- **Outliers.** Squared error grows with the square of the miss, so one extreme point can drag the
  line. Robust losses (Huber) or clipping help.
- **Extrapolation.** A line keeps going outside the range it was trained on. A delivery-time model
  trained on 1–50 km will confidently predict nonsense for 5,000 km.
- **Bag of words ignores order and meaning.** "Not refunded" and "refunded" share a word; synonyms
  share nothing. Two-word n-grams help a little; embeddings help more.
- **Unseen words.** A term not in the training vocabulary contributes nothing at prediction time.
  New product names or new phrasing get ignored.
- **Templated data inflates scores.** The router's top terms include `in`, `is`, and `can you`,
  which reflect how the dataset was generated rather than what customers mean.

When not to use these models: for images, audio, or long free-form text where meaning matters,
start from neural models or embeddings. For tabular data with strong non-linear interactions,
try gradient-boosted trees as well.

### Check your understanding

1. A regression model scores R² = −0.2 on the test set. What does that mean in plain terms?

   <details><summary>Answer</summary>

   Its squared error on the test set is 20% larger than that of always predicting the mean of y.
   It is worse than the trivial baseline, often because it overfit or because the test data comes
   from a different distribution.

   </details>

2. A logistic regression gives p = 0.95 for an example whose true class is 0. What is its log loss
   for that example, and what would it be if p were 0.55?

   <details><summary>Answer</summary>

   −ln(1 − 0.95) = −ln(0.05) = 3.00. With p = 0.55 it is −ln(0.45) = 0.80. Being confidently wrong
   costs almost four times as much as being unsure and wrong.

   </details>

3. You raise `C` from 1 to 1,000 on a text classifier. What happens to the weights, and what risk
   does that create?

   <details><summary>Answer</summary>

   The L2 penalty counts for much less, so weights grow and the model becomes more confident. It
   fits the training data more closely, including its noise and template quirks, so the risk is
   overfitting: training accuracy rises while validation accuracy may fall.

   </details>

4. In a corpus of 3 documents, the word "order" appears in all 3. What IDF does scikit-learn give
   it, and why not 0?

   <details><summary>Answer</summary>

   ln((1 + 3) / (1 + 3)) + 1 = 0 + 1 = 1.0. The "+1" at the end keeps common words at a small
   positive weight instead of removing them entirely; the L2 normalization and the rarer words'
   higher IDF still make common words count less.

   </details>

5. Why is it a bug to call `StandardScaler().fit(all_data)` before `train_test_split`, even if
   accuracy barely changes?

   <details><summary>Answer</summary>

   The scaler's mean and standard deviation then include the test rows, so information about the
   test set reaches training. The test score no longer measures performance on unseen data. The
   effect may be small here, but the same habit with vectorizers, imputers, or feature selection
   can inflate scores a lot, and in production you never have the future data to fit on.

   </details>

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
- **Comparing weights across unscaled features.** A weight's size depends on the feature's units. Only compare weight magnitudes after standardization.
- **`ConvergenceWarning`.** Logistic regression stopped before converging. Scale features or raise `max_iter`.
- **Forgetting the class encoding.** In `load_breast_cancer`, 1 means benign. Check `data.target_names` before interpreting probabilities.
- **Calling `fit` on the test set.** `fit` overwrites the learned state. On a fitted vectorizer or scaler, use `transform` (or call `predict` on the whole pipeline) for new data.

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
