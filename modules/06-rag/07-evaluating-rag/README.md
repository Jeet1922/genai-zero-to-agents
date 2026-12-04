# 06.07 — Evaluating RAG
> Prerequisites: [06.06](../06-citations-and-grounding/README.md) | Time: 2 h | Requires: local (Ollama)
> Library versions: ollama 0.6.4, sentence-transformers 6.3.0, numpy 2.5.5, pydantic 2.14.4

## Learning Objectives

You will be able to:

1. Evaluate a RAG pipeline at both stages, retrieval and generation, and attribute each failure to the first stage that went wrong.
2. Build a golden set with reference answers, source documents, and evidence quotes across question types, and spot when its labels are incomplete.
3. Compute token F1 by hand with SQuAD normalization, and explain what it rewards and what it misses.
4. Run an LLM-as-judge with a rubric and Pydantic-validated verdicts, and measure its limits: position bias, agreement with a cheap metric, and failures on refusals and negation.
5. Put a confidence interval on a score from 40 questions and decide whether a difference between two runs is real.

## Connecting to What You Know

You would not ship a service with only an end-to-end smoke test. When it fails, you want to know
which layer failed: the database query, the business logic, or the serializer. A RAG pipeline has
two layers that fail in different ways. **Retrieval** can miss the passage with the answer.
**Generation** can ignore a passage it was given, or invent something. A single "the answer was
wrong" score cannot tell them apart, so this lesson measures each stage, like unit tests per layer
plus an integration test.

The **golden set** is your regression test suite: fixed inputs with expected outputs, versioned
next to the code. An **LLM judge** is a test oracle that can grade free text, but it is a flaky
oracle, so this lesson tests the tester: it checks the judge against a second metric, against
itself with the inputs swapped, and against you.

## The Big Idea (Plain English)

Think of grading essays in a school. The teacher has an answer key (the golden set). Two kinds of
mistakes happen: the student studied the wrong chapter (retrieval miss), or studied the right
chapter and still wrote a wrong answer (generation error). A good teacher first checks which
chapter the student read, then grades the answer.

Grading 40 essays by hand takes a long time, so the school hires two helpers. The first is a
machine that counts how many words of the essay match the answer key. It is fast, never tired,
and dumb: a correct essay in different words scores low, and a wrong essay that reuses the key's
words scores high. The second helper is a teaching assistant who reads the essay and the key and
says "correct" or "incorrect". The assistant understands paraphrase, but has habits: they prefer
whichever essay they read first, they like long essays, and they sometimes misread a "not".

So the teacher checks the helpers. They give the assistant the same pair of essays in both orders
to see if the order changes the grade. They compare the assistant's grades with the word counter's.
And they grade five random essays themselves. Only then do they trust the class average, and even
then they remember that 40 essays is a small class.

Where the analogy breaks down: a teaching assistant learns and gets more consistent. An LLM judge
does not learn between runs; its habits are fixed by the model and the prompt. And here the
"assistant" is the same model that wrote the essays, which is like letting a student grade their
own work.

## Where You've Seen This

- **Search and recommendation teams** have kept golden query sets with human relevance labels for decades, and gate releases on them.
- **LLM product teams** run an evaluation suite on every prompt or model change, usually a mix of deterministic checks and LLM-judge scores, before shipping.
- **Chatbot leaderboards** use pairwise comparisons by humans and by LLM judges to rank models.
- **Open-source RAG evaluation tools** compute metrics such as faithfulness, context recall, and answer correctness with LLM judges; this lesson builds the same ideas by hand.

## How It Actually Works

### The problem: one score hides two failures

Two questions from the run, both wrong at the end, for different reasons:

- **q10** "Another shop sells the same tent for less. Will you match their price?". Retrieval returned passages from the tent spec sheet and the repair services document, none from the price-adjustment policy that holds the answer. The model correctly said "I don't know based on the documents." The generator did its job. Fixing the prompt would not help.
- **q07** "How much do I need to spend so I don't pay for delivery?". Retrieval returned two passages from the domestic shipping policy, the right document. The model answered with the $500 adult-signature rule. Retrieval did its job. Fixing the index would not help.

An end-to-end "correct / incorrect" counts both as one failure. The fix is to measure retrieval
on its own, generation on its own, and then name the **first** stage that went wrong.

```mermaid
flowchart LR
    G[("golden set<br/>40 questions")] --> R["retrieve top 4"]
    R --> M1["retrieval metrics<br/>recall@k, MRR,<br/>evidence recall"]
    R --> A["generate answer"]
    A --> M2["deterministic metrics<br/>refusal accuracy, token F1"]
    A --> M3["LLM judge<br/>correctness, faithfulness"]
    M3 --> M4["judge checks<br/>position bias, agreement,<br/>human spot-check"]
    M1 --> F["failure category<br/>(first stage that went wrong)"]
    M2 --> F
    M3 --> F
    F --> J[("outputs/rag_eval.jsonl")]
```

*What to notice:* retrieval is scored before the model writes anything, and the judge itself is
measured, not just used.

### Intuition, built step by step

**Step 1: fix the inputs.** A golden set of questions with known answers and known sources.

**Step 2: score retrieval.** Did a passage from the right document come back? Did the exact
evidence sentence come back?

**Step 3: score generation cheaply.** Refusals can be detected by string match, and word overlap
with the reference answer can be counted. Both are free and deterministic.

**Step 4: score generation with a reader.** An LLM judge reads the question, the reference, and
the answer, and returns a verdict in a fixed schema.

**Step 5: check the judge.** Swap the order of inputs and see if the verdict changes. Compare it
with the cheap metric. Grade a random sample yourself.

**Step 6: attribute and save.** Name the first failing stage per question, and write every record
to a file you can diff between runs.

### Golden sets: how to build one

A golden set entry in this course looks like this (from `data/company-docs/golden_qa.jsonl`):

```json
{"id": "q04", "question": "How many years is my Basecamp puffy covered if it falls apart?",
 "answer": "5 years, for defects (not wear or accidents).",
 "source_docs": ["care-guide-down-jacket.md"],
 "source_quote": "The Basecamp is covered by the warranty for 5 years, as long as the problem is a defect and not wear or an accident.",
 "type": "lookup"}
```

How to build one:

1. **Start from real questions**: support tickets, search logs, questions people ask in chat. Rewrite them only to remove personal data. Real questions carry the vocabulary mismatch (06.05) that made-up questions lack.
2. **Write the reference answer from the documents**, short and factual, not from memory.
3. **Record every source document and the evidence quote.** The quote makes the stricter evidence-recall metric possible.
4. **Cover question types on purpose.** This set has 22 **lookup** (one fact in one place), 5 **table** (the answer sits in a table row), 6 **multi_doc** (needs two documents), 3 **conflict** (two documents disagree, 06.06), and 4 **unanswerable** (the documents do not say). Unanswerable questions are the only way to measure whether the system refuses instead of inventing.
5. **Version it next to the code**, and add every production failure you fix as a new entry, like a regression test.

**Incomplete labels are the most common golden-set bug**, and this run has one. q01's reference
lists only `returns-policy.md`, but the FAQ repeats the same sentence ("Unused items in their
original condition can be returned within 60 days of delivery for a full refund"). Retrieval
returned the FAQ, so the document-level metric scored q01 as a **miss** while the evidence-level
metric scored it as a **hit**, and the answer was right. The same pattern shows up for q04, whose
answer ("covered for 5 years") came from a retrieved passage that is not in its source list.
When a "miss" produces a correct answer, check the label before you change the retriever.

### Retrieval metrics: a recap and one addition

From 05.02, with a **hit** meaning a retrieved passage from one of the question's source documents:

- **recall@k**: the share of questions with at least one hit in the top k.
- **MRR@k** (mean reciprocal rank): the average of 1 / (rank of the first hit), with 0 when there is no hit in the top k.

The addition is **evidence recall**: the share of questions where the first 8 words of the golden
quote appear in the retrieved text. A document can be a hit while the paragraph that matters sat at
rank 7. In the run, on 36 answerable questions:

| metric | value | in questions |
|---|---|---|
| recall@1 | 56% | 20 of 36 |
| recall@4 | 86% | 31 of 36 |
| MRR@4 | 0.701 | |
| evidence recall | 75% | 27 of 36 |

Five questions (q09, q28, q30, q31, q33) had a document hit without the evidence sentence. Four
of them are multi_doc questions, which is why multi_doc has 100% recall@4 but only 33% evidence
recall. The generator never saw the sentence it needed, so any "generation error" on those
questions is really a retrieval problem the document metric hid.

### Token F1: the deterministic answer metric

**Token F1** compares the words of the answer with the words of the reference. It was introduced
for the SQuAD reading-comprehension benchmark. First, **SQuAD normalization** makes formatting
irrelevant: lowercase, remove punctuation, remove the articles "a", "an", "the", and collapse
whitespace. Then split into tokens.

- **shared** = the number of tokens in both, counted with multiplicity (a token twice in both counts twice).
- **precision** = shared / answer tokens. It falls when the answer is padded with extra words.
- **recall** = shared / reference tokens. It falls when the answer leaves out facts.
- **F1** = 2 × precision × recall / (precision + recall), the **harmonic mean**, which stays low if either part is low.

**Worked example by hand (q04).** Answer: "The Basecamp puffy is covered for 5 years." Reference:
"5 years, for defects (not wear or accidents)."

1. Normalize the answer: lowercase, drop "." and "the" → `basecamp puffy is covered for 5 years`: 7 tokens.
2. Normalize the reference: drop "," "(" ")" "." → `5 years for defects not wear or accidents`: 8 tokens.
3. Shared tokens: `5`, `years`, `for` → 3.
4. precision = 3/7 = 0.429. recall = 3/8 = 0.375.
5. F1 = 2 × 0.429 × 0.375 / (0.429 + 0.375) = 0.321 / 0.804 = 0.40.

The run printed F1 = 0.40 for q04. The answer got the key fact (5 years) and missed the condition
(defects only), and F1 scored it below the 0.5 pass line used in this lesson. Now q05: the answer
"No, the repair shop at Harbor & Pine Outfitters does not resole TrailRunner GTX Shoes. [2]" shares
9 tokens with "No. Harbor & Pine does not resole TrailRunner GTX Shoes or any other shoes."
(precision 9/14, recall 9/13), so F1 = 0.67, a pass. The citation marker "[2]" became the token
`2` and counted as padding.

The mean token F1 over the 36 answerable questions was 0.37, and 11 of 36 reached 0.5. That is
low, and it does not mean only 11 answers were right. It means the answers were longer than the
short references and phrased differently. Token F1 is a trend line: if it drops between two runs
of the same pipeline, something changed. It is not a grade.

### LLM-as-judge: the rubric, the schema, and the verdicts

An **LLM-as-judge** is a model call that grades an output. This lesson uses two judges:

- **Correctness**: question + reference + answer → `correct`, `partially_correct`, or `incorrect`, with a one-sentence reason. The rubric defines each label and says extra detail is fine, and that a refusal is correct when the reference says the documents do not say.
- **Faithfulness**: retrieved context + answer → `faithful` (true or false) plus the list of unsupported claims. This is the model-based version of 06.06's lexical support check, and it can in principle see negation and paraphrase.

Each judge reply goes through `generate_structured()` from 04.04: the prompt includes the JSON
Schema of a Pydantic model (`CorrectnessVerdict`, `FaithfulnessVerdict`), the reply is parsed and
validated, and an invalid reply gets one repair attempt with the validation error. A `field_validator`
accepts "Correct" or "partially correct" spellings. If the judge never produces valid JSON, the
record is reported as a judge error, never silently counted as a pass or a fail.

```mermaid
sequenceDiagram
    participant E as evaluator
    participant J as judge model
    participant P as Pydantic schema
    E->>J: rubric + JSON Schema + question, reference, answer
    J-->>E: reply text
    E->>P: extract JSON, validate
    alt valid
        P-->>E: CorrectnessVerdict(verdict, reason)
    else invalid
        E->>J: your reply + validation error, "fix it"
        J-->>E: second reply
        E->>P: validate again
        P-->>E: verdict, or StructuredOutputError -> "judge error"
    end
```

*What to notice:* the judge is treated as an unreliable upstream service: validated at the boundary,
retried a bounded number of times, and its failures are counted.

**What the judge got right.** It accepted correct answers phrased differently from the reference:
q26 ("up to $275 per night ... the per diem is $85") was judged correct, as a human would. q21
("You get reimbursed at $0.70 per mile ...", F1 0.20) was also judged correct, although a strict
human might say partially correct because it leaves out the fuel rule.

**What the judge got wrong in this run**, with the same 1.5b model as generator and judge:

- **Refusals.** All 4 unanswerable questions were answered with the exact refusal, and the deterministic check scored refusal accuracy 4/4. The judge marked all 4 "incorrect", although its rubric says a refusal is correct in that case. That is why the per-type table shows 0% "judge correct" for unanswerable and why the overall 78% (31 of 40) understates the pipeline: on answerable questions it is 31 of 36 (86%).
- **Negation.** q05's answer says the shop "does not resole" the shoes, which matches the reference. The judge said "The answer contradicts the reference by stating that the repair shop does not..." and marked it incorrect.
- **Format.** The faithfulness judge produced a valid verdict for only 14 of the 35 answers it was asked about (40 answers minus 5 refusals). The arithmetic is in step 10: 106 judge calls = 40 correctness + 10 pairwise + 14 successful faithfulness calls + 21 failed faithfulness calls × 2 attempts. So "faithful 100%" and "unfaithful answers: none" describe 14 answers, not 35.
- **Self-contradiction.** For q02 the judge returned `faithful: true` and, in the same reply, listed "[1]" as an unsupported claim.

**What judges are generally good and bad at.** Good: deciding whether two phrasings mean the same,
tolerating extra detail, following a clear rubric, explaining a verdict. Bad: exact numbers and
dates inside long text, negation, counting, refusals and other "non-answers", and staying
consistent when irrelevant details (order, length) change. Larger judge models are much better at
all of these than a 1.5b model, which is why production setups use a strong judge and validate it.

### Judge biases

**Position bias**: when asked "which of A and B is better?", a judge prefers one slot regardless of
content. The test: show the same two answers in both orders. Run 1 puts the pipeline answer in
slot A and the reference in slot B. Run 2 swaps them. A consistent judge picks the same
*underlying* answer both times, so its slot choice flips: A then B, or B then A. If it picks slot A
both times, the order decided, and that pair counts as a **flip** (the winner changed when the order
changed).

The run judged 5 pairs, 10 verdicts. Slot A won 9 of 10. Work out the flips from that: with only one
"B" among 10 verdicts, at least 4 pairs must have been (A, A). Each of those is a flip. The fifth
pair contains the single B, so it is (A, B) or (B, A), which is consistent. Flips = 4 of 5. On 4 of
5 questions, this judge's pairwise verdict told you which answer it read first, not which was
better.

Mitigations: judge both orders and keep only consistent verdicts (count the rest as ties);
randomize the order and average over many questions; prefer pointwise grading against a reference
(as the correctness judge does) when you can.

**Verbosity bias**: judges tend to rate longer, more detailed answers higher, even when the extra
text adds nothing or adds errors. Counter it with a rubric that says length does not matter, and
by checking whether the judge's scores correlate with answer length on your data.

**Self-preference**: a model tends to rate text in its own style higher. Here the generator and
the judge are the same model, the cheapest and weakest setup. In production, judge with a
different and preferably stronger model, and measure its agreement with humans.

### Agreement between the judge and token F1

Step 8 cross-tabulates the two generation metrics on the 36 answerable questions:

| | F1 ≥ 0.5 | F1 < 0.5 |
|---|---|---|
| judge correct | 10 | 21 |
| judge not correct | 1 | 4 |

Agreement = (10 + 4) / 36 = 39%. Compare that with chance. The judge said "correct" for 31/36 and
F1 passed 11/36, so two metrics that ignored each other would agree on (31/36 × 11/36) + (5/36 ×
25/36) = 0.263 + 0.096 = 0.360 of questions. 39% against 36% by chance: almost no agreement beyond
chance (Cohen's kappa, which measures exactly this, is (0.389 − 0.360) / (1 − 0.360) = 0.05).

The cells explain why. The 21 "judge correct, F1 fail" cases are mostly long, correct answers such
as q21. The 1 "judge not correct, F1 pass" case is q05, where the judge was wrong. The 4 cases
where both said no (q07, q10, q16, q31) are the real failures to read first. **Disagreements are
the cheapest way to find items for a human to look at.**

### Failure categorization: the first stage that went wrong

`categorize()` assigns one label per question, checked in pipeline order:

1. Unanswerable question: fine if refused, otherwise "generation error (answered instead of refusing)". The deterministic refusal check decides here, not the judge, which is why the judge's 4 wrong verdicts on refusals are not flagged.
2. No valid judge verdict: "judge error".
3. Retrieval missed and the answer is not correct: "retrieval miss". The generator never had a chance.
4. Judge and token F1 disagree: "judge disagreement", meaning "a human should look".
5. Not correct and refused despite evidence, or not correct: "generation error".
6. Correct but judged unfaithful: "generation error (unsupported claims)".

The run produced 22 judge disagreements, 3 generation errors (q07, q16, q31), and 1 retrieval miss
(q10). The order matters: q10's wrong answer is blamed on retrieval, so you fix the index, not the
prompt. And the 22 disagreements are a warning about the metrics, not 22 bad answers; most are
correct, verbose answers.

### Human spot-checks

Step 9 prints 5 records chosen at random with a fixed seed, so the sample is honest and
repeatable. Grade them yourself before reading the judge's verdict. In this run's sample, q26
looks correct and the judge agreed; q10 is a refusal where the answer exists, and the judge's
"incorrect" is right; q21 and q04 are arguably partially correct (q21 leaves out "fuel cannot be
claimed separately", q04 leaves out "defects only"), and the judge said correct; q05 is correct,
and the judge said incorrect. Your agreement rate with the judge on a
sample like this is the number that tells you how far to trust step 5. Five is enough to catch a
broken judge, not to measure a good one; teams typically label 50 to 200 items to validate a judge.

### Why results are saved to outputs/rag_eval.jsonl

Every record, one JSON object per line, includes the question, reference, answer, retrieved ids
and documents, latency, every metric, the judge's verdict and reason, the failure category, and the
generator and judge model names. Saving it makes four things possible:

- **Diffing runs:** after a prompt or index change, compare per-question outcomes, not only averages. A new average of 80% can hide 3 new failures and 4 new successes.
- **Re-judging without regenerating:** try a better judge prompt on the saved answers.
- **Human annotation:** a reviewer can add a `human_verdict` field to the same file.
- **Audit:** which model produced which answer, judged by which model, on which day.

JSON Lines (one object per line) appends cleanly, streams, and diffs line by line.

### Statistics on 40 questions

A score from 40 questions is an estimate with a wide margin. Treat each question as a coin flip
that comes up "correct" with an unknown probability p. With k correct out of n, the estimate is
p̂ = k / n, and its **standard error** (the typical distance between p̂ and the true p) is

SE = √( p̂ × (1 − p̂) / n )

A 95% **confidence interval** is roughly p̂ ± 1.96 × SE. The 1.96 comes from the normal
distribution: 95% of its values lie within 1.96 standard deviations of the mean.

**Worked once, by hand, for the judge's overall 31 of 40:**

1. p̂ = 31 / 40 = 0.775.
2. p̂ × (1 − p̂) = 0.775 × 0.225 = 0.1744.
3. Divide by n: 0.1744 / 40 = 0.00436.
4. SE = √0.00436 = 0.066.
5. 1.96 × 0.066 = 0.129.
6. Interval: 0.775 − 0.129 = 0.646 to 0.775 + 0.129 = 0.904, about **65% to 90%**.

So "78% correct" means "somewhere between 65% and 90%". A second run at 85% would not show a
real improvement. This simple formula misbehaves near 0% and 100%: for 18 of 20 it gives an upper
end above 100%. The **Wilson interval** fixes that (for 31 of 40 it gives 62.5% to 87.7%); use it
in your own reports.

When you compare two pipelines on the *same* questions, a stronger test is to count the questions
that changed: if variant B fixed 6 questions and broke 1, that says more than two overlapping
intervals. This paired view is another reason to save per-question records.

### Why it is designed this way

- **Why both a judge and token F1?** They fail differently. F1 is cheap, deterministic, and blind to meaning. The judge sees meaning and has biases. Disagreements point at what to read.
- **Why judge with a reference answer?** Grading against a reference is easier and more consistent for a model than deciding correctness from scratch.
- **Why a small, fixed label set?** Three labels (correct, partially_correct, incorrect) are easier to apply consistently than a 1-to-10 score, and they validate with a `Literal` type.
- **Why skip faithfulness for refusals?** A refusal makes no factual claims, so the call would cost time and add nothing.

### Variants and related ideas

- **Reference-free metrics:** faithfulness (answer vs context) and answer relevance (answer vs question) need no reference answer, so they can run on production traffic.
- **Context precision and context recall** (from RAGAS): judge-based versions of retrieval metrics that grade each retrieved passage.
- **Pairwise preference evaluation:** compare two systems' answers directly, with both orders.
- **Multiple judges or juries:** several different models vote, which reduces single-model bias.
- **Online evaluation:** user feedback, escalation rates, and sampled judge scores on live traffic (Module 12).

### Failure modes and limits

- **Incomplete golden labels** turn correct retrievals into "misses" (q01, q04).
- **A weak or self-grading judge** produces confident, wrong verdicts (the 4 refusals, q05).
- **Judge format failures** silently shrink the sample (14 of 35 faithfulness verdicts).
- **Small samples** make differences of a few points meaningless.
- **Overfitting the golden set:** tuning prompts until the 40 questions pass is the same trap as tuning on the test set (02.06). Keep a held-out set.
- **Cost:** this run made 146 LLM calls and took 581 s for 40 questions. Judge calls (106) outnumbered generator calls (40) by more than 2 to 1.

### Check your understanding

1. Compute token F1 for the answer "Refunds take 5 business days" against the reference "5 business days after we receive the item".

<details><summary>Answer</summary>

Answer tokens: refunds, take, 5, business, days (5). Reference tokens: 5, business, days, after, we, receive, item (7; "the" is removed). Shared: 5, business, days (3). Precision 3/5 = 0.6, recall 3/7 = 0.429, F1 = 2 × 0.6 × 0.429 / 1.029 = 0.50.

</details>

2. A judge compared 6 pairs in both orders and picked slot A in 11 of 12 verdicts. How many flips are there?

<details><summary>Answer</summary>

Only one verdict is B, so 5 pairs are (A, A) and are flips. The pair with the B is consistent. Flips = 5 of 6.

</details>

3. A question has a retrieval miss and a wrong answer. Why should it be labelled "retrieval miss" and not "generation error"?

<details><summary>Answer</summary>

The generator never saw the evidence, so no prompt change could have fixed it. Labelling by the first failing stage sends you to fix the stage that actually broke.

</details>

4. A new prompt scores 33 of 40 against the old 31 of 40. Is it better?

<details><summary>Answer</summary>

Not demonstrably. 31 of 40 has a 95% interval of about 65% to 90%, and 33 of 40 (82.5%) sits well inside it. Look at the per-question changes instead: how many questions each version fixed and broke.

</details>

5. Why is `outputs/rag_eval.jsonl` more useful than the summary table?

<details><summary>Answer</summary>

It keeps per-question records, so you can diff two runs question by question, re-judge saved answers with a better judge, add human grades, and audit which models produced and judged each answer.

</details>

## Code Walkthrough

- **Prompts:** `GROUNDED_SYSTEM` for the pipeline (same style as 06.06), and three judge prompts: `CORRECTNESS_SYSTEM` (the rubric), `FAITHFULNESS_SYSTEM` (claims against context), `PAIRWISE_SYSTEM` (A or B).
- **Judge schemas:** `CorrectnessVerdict`, `FaithfulnessVerdict`, and `PairwiseVerdict` are Pydantic models with `Literal` labels and `field_validator`s that tidy spelling before validation.
- **`CountingProvider`:** wraps a provider and counts calls without changing behavior, so step 10 can report generator and judge calls separately.
- **`EvalRecord`:** one dataclass per question, written as one JSON line by `save_jsonl()`.
- **`normalize_answer()` and `token_f1()`:** SQuAD normalization and token F1 with `Counter & Counter` for shared tokens with multiplicity.
- **`evidence_key()` and `evidence_found()`:** the first 8 words of the golden quote, searched in the retrieved text with table pipes removed.
- **`judge_correctness()`, `judge_faithfulness()`, `judge_pairwise()`:** each calls `generate_structured()` with one retry and returns `None` on `StructuredOutputError`.
- **`categorize()`:** the first-failing-stage rules above.
- **`main()`:** steps 2 to 10 in order. Step 8's position-bias loop judges the first 5 non-refused answerable questions in both orders; step 9 samples 5 records with `random.Random(7)`.

## Run It

```bash
uv run python modules/06-rag/07-evaluating-rag/main.py
```

Output captured in CI with Ollama `qwen2.5:1.5b` as both generator and judge (the course default is
`qwen2.5:3b`) and `all-MiniLM-L6-v2` on a 4-core CPU. The whole script took 581 s. Trimmed; dropped
lines are marked `...`:

```text
[Step 1] The pipeline under test
------------------------------------------------------------------------
  generator                    ollama / qwen2.5:1.5b
  judge                        ollama / qwen2.5:1.5b
  embedder                     sentence-transformers/all-MiniLM-L6-v2
  passages indexed             332
  retrieval                    dense cosine, top-4
  questions                    40 ({'lookup': 22, 'table': 5, 'multi_doc': 6, 'conflict': 3, 'unanswerable': 4})
  LLM call budget              ~40 answers + up to 80 judge + 10 pairwise

[Step 2] Run the pipeline on every question
------------------------------------------------------------------------
  q01 lookup       miss   4.9s  Based on the information provided in sour...
  q02 lookup       hit    3.8s  Yes, you do not have to pay for the retur...
  ...
  q07 lookup       hit    5.5s  Orders with a total of $500 or more requi...
  ...
  q10 lookup       miss   4.0s  I don't know based on the documents.
  ...
  q40 unanswerable   -    3.3s  I don't know based on the documents.

[Step 3] Retrieval metrics (36 answerable questions)
------------------------------------------------------------------------
  metric           value  meaning
  ---------------  -----  ----------------------------------------------------
  recall@1         56%    top passage is from a source doc
  recall@4         86%    any of the 4 is from a source doc
  MRR@4            0.701  1/rank of first source-doc passage
  evidence recall  75%    first 8 words of the golden quote are in the context
  doc hit, but evidence missing ['q09', 'q28', 'q30', 'q31', 'q33']

[Step 4] Deterministic generation metrics (no LLM needed)
------------------------------------------------------------------------
  refusal accuracy             4/4 unanswerable questions refused
  false refusals               1/36 answerable questions refused
  mean token F1                0.37 (vs reference answer)
  token F1 >= 0.5              11/36
  Token F1 rewards word overlap. A correct answer phrased differently, or padded with
  citations and extra detail, scores low: useful as a cheap trend line, not as a grade.

[Step 5] LLM-as-judge: answer correctness and faithfulness
------------------------------------------------------------------------
  correctness verdicts         {'correct': 31, 'incorrect': 9}
  faithfulness judged          14 (refusals skipped)
  unfaithful answers           none
  example (q02) unsupported    [1]

[Step 6] Report: overall and per question type
------------------------------------------------------------------------
  type          n   recall@4  evidence  judge correct  faithful  mean F1  refusal acc
  ------------  --  --------  --------  -------------  --------  -------  -----------
  lookup        22  82%       82%       82%            100%      0.34     -
  table         5   80%       80%       100%           100%      0.40     -
  multi_doc     6   100%      33%       83%            100%      0.43     -
  conflict      3   100%      100%      100%           100%      0.39     -
  unanswerable  4   -         -         0%             -         -        100%
  OVERALL       40  86%       75%       78%            100%      0.37     100%

[Step 7] Failures and flags, by the first stage that went wrong
------------------------------------------------------------------------
  by category                  {'judge disagreement (judge vs token F1)': 22, 'generation error (wrong or incomplete)': 3, 'retrieval miss': 1}
  ...
  q05 [lookup] judge disagreement (judge vs token F1)
      Q: The tread on my trail runners is gone. Can your repair shop p...
      judge=incorrect  F1=0.67  docs=['repair-services.md', 'care-guide-footwear.html']  why: The answer contradicts the reference by stating...
  ...
  q07 [lookup] generation error (wrong or incomplete)
      Q: How much do I need to spend so I don't pay for delivery?
      judge=incorrect  F1=0.10  docs=['shipping-policy-domestic.md', 'shipping-policy-domestic.md']  why: The reference answer does not address the quest...
  ...
  q10 [lookup] retrieval miss
      Q: Another shop sells the same tent for less. Will you match the...
      judge=incorrect  F1=0.00  docs=['spec-sheet-ridgeline-2p-tent.html', 'repair-services.md']  why: The answer contradicts the reference, which sta...
  ...

[Step 8] Limits of the judge
------------------------------------------------------------------------
  (1) Position bias: pipeline answer vs. reference answer, judged in both orders
  pairs judged in both orders  5/5
  flips (order changed winner) 4/5
  answer in slot A won         9/10 times (50% = no slot preference)
      Mitigation: judge both orders and keep only consistent verdicts, or randomize.

  (2) Judge verdict == 'correct' vs. token F1 >= 0.5
                     F1 pass  F1 fail
  -----------------  -------  -------
  judge correct      10       21
  judge not correct  1        4
  agreement                    14/36 (39%)
      'judge correct, F1 fail' is usually a verbose but right answer; 'judge not
      correct, F1 pass' is usually the judge missing a wrong number among right words.

[Step 9] Human spot-check: grade these 5 yourself
------------------------------------------------------------------------

  q21 [lookup]
    question:  I drove my own car to a trade show. How much do I get back per mile?
    reference: $0.70 per mile, and fuel cannot be claimed separately.
    answer:    You get reimbursed at $0.70 per mile for mileage when you use your own car for ground transportation to a trade show.
    judge:     correct (The answer correctly states that you get reimbursed at $0.70 per mile for mil...)
    your grade: correct / partially_correct / incorrect ?
  ...

  q05 [lookup]
    question:  The tread on my trail runners is gone. Can your repair shop put new soles on them?
    reference: No. Harbor & Pine does not resole TrailRunner GTX Shoes or any other shoes.
    answer:    No, the repair shop at Harbor & Pine Outfitters does not resole TrailRunner GTX Shoes. [2]
    judge:     incorrect (The answer contradicts the reference by stating that the repair shop does not...)
    your grade: correct / partially_correct / incorrect ?

[Step 10] Save results and report cost
------------------------------------------------------------------------
  saved                        40 records -> outputs/rag_eval.jsonl
  generator calls              40
  judge calls                  106
  total LLM calls              146
  total time                   580.1 s
```

How to read it: retrieval is decent (86% recall@4) but evidence recall exposes the multi_doc
weakness (33%). The judge's 78% is dragged down by its own mistakes on the 4 correct refusals, its
faithfulness numbers cover only 14 answers, and its pairwise verdicts are mostly decided by
position. With this 1.5b judge, trust the deterministic metrics more than the judge, and use the
judge's disagreements as a reading list. The step 8 hint about "a wrong number among right words"
is the general pattern; in this run the one such case (q05) was a misread negation.

## Experiment

1. Use a different, larger model as the judge: call `main(judge=get_provider(model="qwen2.5:3b"))` (with `get_provider` from `common.llm`) while `GENAI_OLLAMA_MODEL=qwen2.5:1.5b` keeps the generator on the small model. Do the 4 refusal verdicts and q05 change? Do flips drop?
2. Change `F1_PASS` to 0.3. How does agreement with the judge change, and what does that tell you about the threshold?
3. Raise `JUDGE_RETRIES` to 2. How many more faithfulness verdicts are valid, and how many more calls does it cost?
4. Add `source_docs` for q01 (`faq.html`) and q04 in a copy of the golden set and rerun. How do recall@4 and the failure categories change?
5. Compute the Wilson 95% interval for recall@4 (31 of 36) and for refusal accuracy (4 of 4). What does the second one tell you about testing refusals with 4 questions?

## Exercises

Open `exercises.py`.

1. **Easy:** `normalize_answer(text)`: SQuAD normalization in the documented order.
2. **Medium:** `token_f1(prediction, reference)`: token F1 with multiplicity and the empty-input rules.
3. **Hard:** `summarize(results)`: per-type and overall rates that skip `None` values correctly and report how many faithfulness verdicts exist.

```bash
uv run pytest modules/06-rag/07-evaluating-rag --target=exercises
```

## Common Pitfalls

- **Only measuring the final answer.** You cannot tell a retrieval miss from a generation error, and you fix the wrong stage.
- **Trusting the judge because it explains itself.** A fluent reason can come with a wrong verdict (q05). Validate the judge against humans.
- **Letting judge failures disappear.** Count invalid verdicts; a "100% faithful" over 14 of 35 answers is not 100% of anything.
- **Judging pairs in one order.** With 4 of 5 flips, a single-order comparison measures position, not quality.
- **Reading a few points of difference as progress.** On 40 questions, the 95% interval is about ±13 points.
- **Incomplete golden labels.** List every document that contains the answer, or correct retrievals count as misses.

## Industry Reality Check

- **Established:** golden sets versioned with the code; separate retrieval and generation metrics; LLM judges with explicit rubrics and structured outputs; human review of samples and of judge disagreements.
- **Emerging:** reference-free judges on production traffic; judge ensembles; standard RAG metric suites such as faithfulness and context recall; calibrating judges against human labels as a routine step.
- **Likely hype:** "the LLM judge replaces human evaluation". In this run, the judge marked every correct refusal as incorrect, misread a negation, failed to return a valid faithfulness verdict 21 of 35 times, and let position decide 4 of 5 pairwise comparisons.

## Key Takeaways

- Measure retrieval and generation separately, and label each failure with the first stage that went wrong.
- Golden sets need reference answers, every source document, evidence quotes, and unanswerable questions.
- Token F1 is a cheap trend line; an LLM judge sees meaning but has position, verbosity, and self-preference biases.
- Test the judge: both orders (4 of 5 flips here), agreement with F1 (39%, near chance), and human spot-checks.
- 31 of 40 correct means roughly 65% to 90%; compare runs question by question from the saved JSONL.

## Go Deeper

- 📄 **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena**, Zheng et al. (Intermediate). Measures position, verbosity, and self-enhancement biases of LLM judges and how well strong judges agree with humans. [arxiv.org](https://arxiv.org/abs/2306.05685)
- 📄 **RAGAS: Automated Evaluation of Retrieval Augmented Generation**, Es, James, Espinosa-Anke, and Schockaert (Intermediate). Defines reference-free faithfulness, answer relevance, and context metrics for RAG. [arxiv.org](https://arxiv.org/abs/2309.15217)
- 📄 **SQuAD: 100,000+ Questions for Machine Comprehension of Text**, Rajpurkar, Zhang, Lopyrev, and Liang (Beginner). The benchmark that introduced the exact-match and token F1 answer metrics used here. [arxiv.org](https://arxiv.org/abs/1606.05250)

## Next

[06.08 — The Same Pipeline with LangChain](../08-rag-with-a-framework/README.md)
