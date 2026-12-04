# 06.06 — Citations and Grounding
> Prerequisites: [06.05](../05-query-transformation/README.md) | Time: 1.5 h | Requires: local (Ollama)
> Library versions: ollama 0.6.4, sentence-transformers 6.3.0, numpy 2.5.5

## Learning Objectives

You will be able to:

1. Define grounding and hallucination in a RAG answer, and write a prompt with a citation format and an exact refusal sentence that code can check.
2. Check a cited answer with plain code: citation coverage, invalid citation numbers, refusal detection, and a lexical support score you can compute by hand.
3. Use quote-first answering and verify every quote verbatim against the sources.
4. Resolve conflicting sources by recency and by scope, using the holiday-returns notice as the example.
5. Explain what lexical checks cannot catch (paraphrase and negation), and read the naive-versus-grounded results of a small model honestly.

## Connecting to What You Know

A grounded answer is a function whose every output carries a trace ID back to the input that
produced it. You would never accept a log line that says "payment failed" with no request ID; you
need to find the request. A **citation** is that ID: each sentence of the answer points at the
numbered source passage it came from. The checks in this lesson are the assertions you would
write in a contract test: "every sentence has an ID", "every ID exists", "the content of the
sentence appears in the referenced record". They are cheap, deterministic, and run without a
second model, like schema validation at an API boundary (04.04).

## The Big Idea (Plain English)

Think of a junior analyst who writes a report for a court case. The rule in that office is strict:
every sentence of the report must end with a reference to a page in the evidence binder, and if the
binder does not cover a question, the analyst writes "the evidence does not say" instead of guessing.
A reviewer checks the report mechanically. Does every sentence have a reference? Does each
reference point at a page that exists? Do the words of the sentence actually appear on that page?

That is grounding. The binder is the set of retrieved passages. The report is the LLM's answer.
The rule "reference every sentence, or say the evidence does not say" is the grounded prompt. The
reviewer is a small amount of code. A stricter office goes one step further: the analyst must first
copy the exact supporting sentence from the binder, and only then write the conclusion. Copied
text can be checked character by character, so a fabricated quote is caught immediately.

When two pages in the binder disagree, the analyst must say which one wins and why: the newer
memo, or the memo that specifically covers this case.

Where the analogy breaks down: the analyst understands the pages. The LLM produces plausible text
and plausible reference numbers. It can attach [2] to a sentence that page 2 never supports, and the
mechanical reviewer only checks *words*, not meaning. "Gift cards can be returned" and "gift cards
cannot be returned" share almost all their words. The reviewer would pass both.

## Where You've Seen This

- **AI search and answer engines** show numbered footnotes after sentences, linking to the web pages used.
- **Enterprise assistants** over internal documents (HR, IT, policy) show which document and section each answer came from, so employees can check it.
- **Legal and medical research tools** require quotes with exact page or paragraph references, because an unsupported sentence is a liability.
- **Customer support copilots** show agents the source passage next to a suggested reply, and the agent approves it.

## How It Actually Works

### The problem: a fluent answer with nothing behind it

A **hallucination** is a statement in the answer that the model produced without support from
its input or from facts. In RAG the input is the retrieved sources, so the useful definition is
narrow: a sentence is **grounded** if the cited sources state it or it follows directly from
them, and **ungrounded** otherwise, even if it happens to be true in the real world.

The clearest test is a question the documents cannot answer. The golden set has four such
**unanswerable** questions, for example q37 "Do you give a discount to college students?". No document
mentions students. Any answer other than a refusal was invented. In the run, a **naive prompt**
("Answer the question using the context") answered 2 of the 4 unanswerable questions anyway. The
grounded prompt answered 1 of 4. The model used here (qwen2.5:1.5b) is small, and that one invented
answer is a real hallucination that reached the output.

### Intuition, built step by step

**Step 1: number the sources.** Put each retrieved passage in the prompt with a number, its
document name, and its "last updated" date: `[1] holiday-returns-2026.md (last updated October 15,
2026)`. Numbers are short, which matters because the model writes them many times.

**Step 2: ask for a citation per sentence.** "End every sentence with the number of the source
that supports it, in square brackets." This turns "is the answer supported?" into many small
questions, one per sentence.

**Step 3: define the refusal as an exact string.** "If the sources do not contain the answer,
reply with exactly: I don't know based on the documents." An exact string can be detected with a
string match. A vague "say you don't know" produces a dozen phrasings.

**Step 4: check the answer in code.** Split the answer into sentences, find the citation numbers in
each, and measure.

**Step 5: check that the cited source contains the sentence's content.** Compare the meaningful
words of each sentence with the words of the source it cites. Low overlap means "look at this one".

**Step 6: when possible, demand quotes.** Ask the model to copy the supporting sentence word for
word before answering, then check that the quote is really in a source.

```mermaid
flowchart LR
    Q[question] --> R["retrieve top 4"]
    R --> N["number sources<br/>[1]..[4] + doc + date"]
    N --> P["grounded prompt<br/>cite every sentence<br/>exact refusal sentence"]
    P --> L[LLM]
    L --> A[answer]
    A --> C1["refusal?<br/>string match"]
    A --> C2["citation coverage<br/>invalid numbers"]
    A --> C3["lexical support<br/>per cited sentence"]
    C1 --> V{"flag for review?"}
    C2 --> V
    C3 --> V
```

*What to notice:* every rule in the prompt has a matching check after the model. A rule with no
check is a hope, not a requirement.

### Citation formats

- **Numbered brackets after sentences** (`... within 60 days [1].`). Compact, easy to parse with a regular expression, and the format this lesson uses. `[2][3]` and `[2, 3]` both mean "sources 2 and 3".
- **Document-level citations** ("Sources: returns-policy.md"). Easy for the model, but you cannot tell which sentence came from where.
- **Quotes with citations** (`"Unused items ... 60 days" [1]`). The strongest form: a quote can be verified verbatim.
- **Structured output** (JSON with `{"sentence": ..., "source_ids": [...]}`, validated with Pydantic as in 04.04). Removes parsing ambiguity at the cost of a more complex prompt, and small models often break the format.

Whatever the format, cite **passages**, not whole documents, so a reviewer can find the sentence in
seconds.

### Precise definitions of the checks

For an answer split into sentences s₁ … sₘ, with n numbered sources:

- **Citation coverage** = (number of sentences with at least one valid citation) / m. A citation is **valid** if its number is between 1 and n. Coverage 1.0 means every sentence points somewhere.
- **Invalid citations** = the distinct cited numbers outside 1..n, such as [7] when there are 4 sources. Always a bug: the model invented a source.
- **Refusal detection** = the exact refusal sentence, or a common way of saying the same thing ("the sources do not mention", "I cannot find"), matched with a regular expression.
- **Lexical support** of one cited sentence s:

  support(s) = |W(s) ∩ W(cited sources)| / |W(s)|

  - **W(x)** is the set of **content words** of text x: lowercase words with stopwords ("the", "can", "be", "my", ...) removed, numbers such as "7.50" kept whole, and a crude plural fold ("days" becomes "day").
  - **|W(s)|** is how many distinct content words the sentence has. The numerator counts how many of them appear anywhere in the sources the sentence cites.
  - The result is a share between 0 and 1. The lesson flags a sentence as "possibly unsupported" when support is below 0.5.

  It answers "does this sentence talk about things its sources mention?". It does not answer "is it true?".

### Worked example by hand: lexical support for one sentence

Source [4] is the "Extended return window" passage of the holiday notice:

> Extended return window: Items purchased between November 1, 2026 and December 24, 2026 can be
> returned until January 31, 2027. This replaces the standard 60-day window for those purchases,
> but only when the extended date is later than the standard one. A purchase delivered on December
> 20, 2026, for example, would normally be returnable until February 18, 2027, so the standard
> 60-day window applies to it instead. The extension applies to unused items in original condition,
> bought online, by phone, or in any Harbor & Pine store in the United States.

**Sentence A:** "A gift bought on November 20, 2026 can be returned until January 31, 2027 [4]."

1. Remove the citation and lowercase. Drop stopwords: "a", "on", "can", "be", "until".
2. Content words W(A): {gift, bought, november, 20, 2026, returned, january, 31, 2027}. That is 9 words.
3. Look each one up in W([4]): bought ✓ ("bought online"), november ✓, 20 ✓ ("December 20"), 2026 ✓, returned ✓, january ✓, 31 ✓, 2027 ✓, gift ✗.
4. support(A) = 8 / 9 = 0.89. Above 0.5, so "ok".

Notice that "20" matched because "December 20" appears, not "November 20". The check matches words,
not facts.

**Sentence B:** "Holiday purchases are refunded to your original card within 3 days [4]."

1. W(B) = {holiday, purchase, refunded, original, card, within, 3, day}: 8 words ("purchases" and "days" folded to "purchase" and "day").
2. Found in [4]: purchase ✓, original ✓ ("original condition"), day ✓ ("60-day" splits into "60" and "day"). Not found: holiday, refunded, card, within, 3.
3. support(B) = 3 / 8 = 0.375. Below 0.5, so "possibly unsupported". Correct: [4] says nothing about refund timing.

**Sentence C:** "Gift cards bought in November can be returned until January 31, 2027 [4]."

1. W(C) = {gift, card, bought, november, returned, january, 31, 2027}: 8 words.
2. Found: bought, november, returned, january, 31, 2027. Not found: gift, card.
3. support(C) = 6 / 8 = 0.75. "ok". But the sentence is **false**: the same notice says gift cards are final sale and cannot be returned. The check passed a wrong sentence, because most of its words are in the source. That is the core limit of lexical checks, covered below.

### Quote-first answering and verbatim verification

**Quote-first** asks the model to write the evidence before the answer:

```text
Quotes:
"<exact sentence from a source>" [n]
Answer:
<your answer, with citations>
```

Two things improve. The model commits to evidence before it writes a conclusion, so the
conclusion tends to follow the evidence. And a quote is checkable with no judgment: normalize both
sides (curly quotes to straight, runs of whitespace to one space, lowercase), then test whether the
quote is a substring of one source. It must be found inside *one* source, not stitched from two. A
quote that is not found is a fabricated or altered quote.

The run shows the limits with a 1.5-billion-parameter model. For q01 the model produced four
"quotes": one verbatim ("How long do I have to return something?", a section heading from the FAQ)
and three that were not sentences at all ("FAQ", "Shipping Policy - Domestic", "International
Shipping"), so 3 of 4 failed verification. For q07 it ignored the format entirely, and its answer
cited the $500 adult-signature rule, which does not answer a question about free delivery. Overall
1 of 4 quotes verified. Also note: the one verbatim quote was a heading, not evidence. **Verbatim
proves the text exists, not that it supports the answer.**

### Handling conflicting sources

Documents disagree. The run's q34 asks: "I bought a down jacket as a gift on November 20, 2026 and
it hasn't been worn. Can I still return it on January 25, 2027?". Two documents apply:

| document | last updated | rule |
|---|---|---|
| returns-policy.md | March 2, 2026 | unused items within 60 days of delivery |
| holiday-returns-2026.md | October 15, 2026 | purchases November 1 to December 24, 2026 returnable until January 31, 2027, only when that date is later than the standard one |

Resolve it by hand. Assume delivery on November 20, 2026. The standard window is 60 days: 10 days
remain in November, 31 in December, which makes 41, and 19 more reach January 19, 2027. The
holiday date, January 31, is later, so the notice applies. January 25 is before January 31: yes,
the jacket can be returned.

Two rules decide conflicts, and you need both:

- **Recency:** the newer document wins when both cover the same case. The notice (October 15) is newer than the policy (March 2). This is why `format_sources()` puts the "last updated" date in every source header: a passage cut from the middle of a document no longer contains its date line, so without the header the model cannot know which source is newer.
- **Scope:** the more specific document wins for the cases it covers, and only those. The returns policy says so itself ("the notice takes priority for the purchases it covers"). The notice excludes orders shipped outside the United States. For q36 (an order shipped to Germany), the newer notice does *not* win; the 30-day international window does. Pure "prefer the newest" would answer q36 wrong.

```mermaid
flowchart TD
    S["two sources disagree"] --> A{"does the newer or more specific<br/>source cover this exact case?"}
    A -->|"yes (q34: bought Nov 20, shipped in the U.S.)"| N["use it: holiday notice,<br/>return until Jan 31, 2027"]
    A -->|"no (q36: shipped to Germany)"| O["use the source whose scope fits:<br/>30-day international window"]
    N --> E["say which source won and why, with citations"]
    O --> E
```

*What to notice:* recency only breaks ties between sources that cover the same case; scope decides
whether a source applies at all.

The grounded prompt's rule 4 ("prefer the most recently updated source and say so") covers only
recency. In the run, neither prompt mentioned recency in its answers to the two conflict questions
(0/2 for both). The grounded answer to q34 reached the right conclusion ("Yes, you can return the
down jacket on January 25, 2027") but garbled the reason and cited nothing.

### What the run measured

Step 3, on 10 questions (4 answerable, 2 conflict, 4 unanswerable):

| prompt | answered unanswerable | refused answerable | citation coverage | flagged / checked | conflict: recency |
|---|---|---|---|---|---|
| naive | 2/4 | 0/6 | 0% | 0/0 | 0/2 |
| grounded | 1/4 | 0/6 | 33% | 2/3 | 0/2 |

- **Hallucination proxy:** the grounded prompt halved invented answers to unanswerable questions, from 2 to 1 of 4. It did not cause any false refusals (0 of 6 answerable questions refused).
- **Citations:** the naive prompt never cites (it was not asked to). The grounded prompt asked for a citation on every sentence, and the small model complied on only 33% of the sentences, averaged over the answerable questions it answered.
- **Support:** across all grounded answers, only 3 sentences carried a valid citation, and 2 of those 3 had lexical support below 0.5.
- **No invalid citations** appeared for either prompt.

These are 10 questions with a 1.5b model, so read them as a demonstration of the checks, not as a
benchmark of the prompts. The useful conclusion is about the checks: they turned "the answers look
fine" into specific, countable problems (one invented answer, low coverage, two weakly supported
sentences) without calling a second model.

### Why it is designed this way

- **Why code checks and not a second LLM?** They are free, instant, deterministic, and cannot hallucinate. They catch the most common failures: no citation, invented source numbers, sentences about things the sources never mention. 06.07 and Module 12 add model-based judges for what code cannot see.
- **Why per-sentence citations and not one list at the end?** A list at the end cannot be checked sentence by sentence, and readers cannot tell which claim came from where.
- **Why an exact refusal string?** It turns refusal detection into a string match, so refusal rates can be measured on every run. The lesson also matches common rephrasings, because small models rarely copy the sentence exactly.
- **Why 0.5 as the support threshold?** It is a starting point that flags sentences where most content words are missing from the source. Tune it on your own answers: count how many flagged sentences a human agrees were unsupported.

### Variants and related ideas

- **Natural language inference (NLI) checks:** a small classifier model reads (source, sentence) and predicts "entails", "contradicts", or "neutral". It handles paraphrase and negation better than word overlap.
- **LLM judges for faithfulness** (06.07): a model splits the answer into claims and checks each against the context.
- **Constrained or structured citation output:** answers as JSON with source ids per sentence, validated against a schema.
- **Attribution in the retrieval layer:** passing passage ids and character offsets through the pipeline so the interface can highlight the exact source span.
- **Abstention thresholds:** refusing before generation when retrieval scores are all low.

### Failure modes and limits

- **Paraphrase lowers support for correct sentences.** "Your money goes back to the card you paid with" shares almost no words with "the refund is issued to the original payment method", so a correct sentence is flagged.
- **Negation is invisible.** Sentence C above scored 0.75 while stating the opposite of the source. "Gift cards can be returned" scores 1.0 against a source that says "gift cards ... still cannot be returned": every content word of the sentence (gift, card, returned) is in the source.
- **Numbers match by accident.** "20" matched "December 20" in sentence A. A wrong date built from numbers that appear elsewhere in the source passes.
- **Citations can be plausible and wrong.** The model can cite [2] for a fact from [3]. Coverage counts it as cited; only the support check (and a human) can notice.
- **Verbatim quotes can be irrelevant.** The one verified quote in the run was a heading.
- **Small models ignore format rules.** 33% coverage here. Expect better compliance from larger models, and always measure rather than assume.
- **When not to rely on lexical checks alone:** high-stakes answers (legal, medical, money), answers with many numbers, and any domain where negation matters. Add an NLI model or a judge, and human review.

### Check your understanding

1. An answer has 4 sentences given 4 sources. Their citations are [1], none, [2][5], [3]. What are the citation coverage and the invalid citations?

<details><summary>Answer</summary>

Sentences 1, 3, and 4 have at least one valid citation ([2] is valid even though [5] is not), so coverage = 3/4 = 75%. Invalid citations: [5].

</details>

2. Compute the lexical support of "Pro members keep their 90-day window [1]." against the source "Pro members keep their 90-day window if it ends later than January 31, 2027." Use the lesson's stopword list ("their" is a stopword).

<details><summary>Answer</summary>

Content words of the sentence: {pro, member, keep, 90, day, window} ("members" folds to "member", and "90-day" splits into "90" and "day"). All 6 appear in the source, so support = 6/6 = 1.0.

</details>

3. Why does the source header include "last updated", when the documents already contain that line?

<details><summary>Answer</summary>

Retrieval returns passages, not whole documents. A passage from the middle of a document does not contain its "Last updated" line, so the model cannot apply a recency rule unless the header carries the date.

</details>

4. The holiday notice is newer than the international shipping policy. Why does the international policy win for an order shipped to Germany?

<details><summary>Answer</summary>

Scope. The notice explicitly does not apply to orders shipped outside the United States, so it does not cover this case at all. Recency only decides between sources that both cover the case.

</details>

5. A quote-first reply contains a quote that verifies verbatim. Name two ways the answer can still be wrong.

<details><summary>Answer</summary>

The quote may be irrelevant (a heading, or a sentence about a different product), and the answer may not follow from the quote (it may contradict or overreach it). Verbatim verification only proves the text exists in a source.

</details>

## Code Walkthrough

- **`GROUNDED_SYSTEM`:** five numbered rules: cite every sentence, use only the sources, the exact refusal sentence, prefer the most recent source on conflict, at most 4 sentences. `QUOTE_FIRST_SYSTEM` adds rule 6 with the `Quotes:` / `Answer:` format.
- **`split_answer_sentences()`:** splits on `.`, `!`, `?` followed by whitespace, keeps trailing citations with their sentence, treats a line of only citations as part of the previous sentence, and does not split on "$7.50", "e.g.", or "U.S.".
- **`citations_in()` and `citation_report()`:** parse `[1]`, `[2][3]`, and `[1, 4]`, then compute coverage, invalid numbers, and the uncited sentences.
- **`content_words()` and `support_score()`:** the lexical support formula above, with the stopword list `STOPWORDS` and the plural fold.
- **`is_refusal()`:** the exact sentence or a `REFUSAL_LIKE` regular expression for common rephrasings.
- **`verify_quotes()` and `parse_quote_first()`:** normalization and the one-source substring test, and the split of a quote-first reply at its `Answer:` marker.
- **`format_sources()`:** numbers each passage and adds the document name and its "last updated" date, read from the document with the `UPDATED` pattern.
- **`main()`:** step 2 sends each question with both prompts, step 3 builds the comparison table, step 4 prints one grounded answer with the per-sentence table, step 5 runs quote-first on q01 and q07.

## Run It

```bash
uv run python modules/06-rag/06-citations-and-grounding/main.py
```

Output captured in CI with Ollama `qwen2.5:1.5b` (the course default is `qwen2.5:3b`) and
`all-MiniLM-L6-v2` on a 4-core CPU. The whole script took 145 s. Trimmed; dropped lines are
marked `...`:

```text
[Step 1] Retrieve the top 4 passages for each question
------------------------------------------------------------------------
  passages                     332
  documents with a date        30/30
  chat model                   ollama / qwen2.5:1.5b
  questions                    q01 (lookup), q07 (lookup), q23 (table), q28 (multi_doc), q34 (conflict), q35 (conflict), q37 (unanswerable), q38 (unanswerable), q39 (unanswerable), q40 (unanswerable)
  LLM call budget              20 + 2 quote-first

[Step 2] Ask every question with a naive prompt and a grounded prompt
------------------------------------------------------------------------
  q01 done
  ...
  q40 done
  LLM calls so far             20

[Step 3] Check every answer: refusals, citations, lexical support
------------------------------------------------------------------------
  prompt    answered unanswerable  refused answerable  citation coverage  invalid cites  flagged/checked  conflict: recency
  --------  ---------------------  ------------------  -----------------  -------------  ---------------  -----------------
  naive     2/4                    0/6                 0%                 0              0/0              0/2
  grounded  1/4                    0/6                 33%                0              2/3              0/2
  answered unanswerable = a hallucination proxy: the documents do not say, so any
  answer was invented. Coverage is averaged over answerable questions it answered.
  flagged = cited sentences with lexical support below 0.5.

[Step 4] One grounded answer, sentence by sentence
------------------------------------------------------------------------
  q34 (conflict): I bought a down jacket as a gift on November 20, 2026 and it hasn't been worn. Can I still return it on January 25, 2027?

  Sources:
    [1] holiday-returns-2026.md, last updated October 15, 2026
        Holiday Returns Notice 2026: Last updated: October 15, 2026 Every year a large
        share of our gear is bought as gifts, and the person who receives a gift often
        opens it weeks after it was delivered. This notice extends the return window
        fo...
    [2] holiday-returns-2026.md, last updated October 15, 2026
        ...
    [3] price-adjustment-policy.md, last updated March 2, 2026
        ...
    [4] holiday-returns-2026.md, last updated October 15, 2026
        Extended return window: Items purchased between November 1, 2026 and December
        24, 2026 can be returned until January 31, 2027. This replaces the standard
        60-day window for those purchases, but only when the extended date is later
        than th...

  Grounded answer:
    Yes, you can return the down jacket on January 25, 2027, because it falls within
    the extended return window of November 1, 2026 to December 24, 2026, which extends
    the standard 60-day window to January 31, 2027.

  #  sentence                                      cites  support  verdict
  -  --------------------------------------------  -----  -------  -----------------
  1  Yes, you can return the down jacket on Ja...  -      -        no valid citation

  The naive answer to the same question, for contrast:
    Yes, you can return the down jacket as it hasn't been worn. The extended return
    window applies to unused items in original condition, bought online, by phone, or
    in any Harbor & Pine store in the United States. Since the purchase was made on
    November 20, 2026, and the return window extends until January 31, 2027, you can
    return the jacket on January 25, 2027.

[Step 5] Quote-first: copy the evidence, then answer, then verify the quotes in code
------------------------------------------------------------------------

  q01: I bought a jacket online and never wore it, tags still on. How long do I have to send it back?
    [verbatim] "How long do I have to return something?"
    [NOT FOUND] "FAQ"
    [NOT FOUND] "Shipping Policy - Domestic"
    [NOT FOUND] "International Shipping"
    answer: [1] "How long do I have to return something?" states that unused items in their original condition can be returned wi...
    answer citation coverage: 67%

  q07: How much do I need to spend so I don't pay for delivery?
    (no quotes found in the reply: the model ignored the format)
    answer: [1] Orders with a total of $500 or more require an adult signature on delivery. Customers cannot waive this requireme...
    answer citation coverage: 33%

  quotes verified verbatim     1/4
  LLM calls in total           22
  LLM time in total            135.2 s
```

How to read it: on q34 both prompts reached the right conclusion, and the naive answer gave the
clearer reason. The grounded answer broke its own citation rule, and the per-sentence table caught
it. In step 5 the checks caught three non-quotes and a reply that ignored the format. With the
default 3b model, expect higher citation coverage; rerun and compare.

## Experiment

1. Switch to the course default model (`GENAI_OLLAMA_MODEL=qwen2.5:3b` in `.env`) and rerun. How do citation coverage and "answered unanswerable" change?
2. Remove the date from `format_sources()` (drop the `(last updated ...)` part). Does the grounded answer to q34 change?
3. Change rule 4 of `GROUNDED_SYSTEM` to mention scope: "A notice that covers a specific case overrides the general policy for that case only." Add q36 to `QUESTION_IDS` and check the answer.
4. Lower `SUPPORT_THRESHOLD` to 0.3 and raise it to 0.7. Read the flagged sentences each time and decide which threshold matches your own judgment.
5. Write three sentences about the holiday notice, one correct, one paraphrased, one negated, and compute `support_score()` for each in a Python shell.

## Exercises

Open `exercises.py`.

1. **Easy:** `split_answer_sentences(text)`: split an answer into sentences, keeping citations with their sentence and handling "$7.50" and abbreviations.
2. **Medium:** `citation_report(answer, n_sources)`: coverage, invalid numbers, and uncited sentences.
3. **Hard:** `verify_quotes(quotes, sources)`: normalized verbatim matching within a single source.

```bash
uv run pytest modules/06-rag/06-citations-and-grounding --target=exercises
```

## Common Pitfalls

- **Counting citations as proof.** A citation says where the model claims a fact came from. Check that the source supports it.
- **A vague refusal instruction.** "Say if you don't know" yields many phrasings you cannot detect. Give one exact sentence and also match common variants.
- **Dropping metadata from passages.** Without dates and document names in the source headers, the model cannot resolve conflicts, and the user cannot check anything.
- **"Newest wins" as the only conflict rule.** Scope decides whether a document applies at all, as q36 shows.
- **Treating a low support score as a hallucination verdict.** It means "a human or a judge should look"; correct paraphrases score low too.
- **Trusting verbatim quotes blindly.** A real quote can be irrelevant to the answer.

## Industry Reality Check

- **Established:** numbered sources with per-sentence citations; an explicit refusal path for missing evidence; showing sources to users; cheap deterministic checks on every answer.
- **Emerging:** quote-first and span-level attribution with highlighted source text; NLI models and LLM judges for faithfulness on every response; citation-aware fine-tuned models.
- **Likely hype:** "citations eliminate hallucinations". In this run, the grounded prompt still answered 1 of 4 unanswerable questions, and only 33% of answer sentences carried a citation. Citations make hallucinations *checkable*, not impossible.

## Key Takeaways

- A grounded answer cites a source for every sentence and refuses with an exact sentence when the sources do not say.
- Every prompt rule needs a code check: coverage, invalid numbers, refusal match, lexical support, verbatim quotes.
- Lexical support is the share of a sentence's content words found in its cited sources; it misses negation and flags paraphrase.
- Resolve conflicts by scope first, then recency, and put each source's date in its header.
- In this run the grounded prompt halved invented answers (2/4 to 1/4) but reached only 33% citation coverage with a 1.5b model.

## Go Deeper

- 📄 **RAGAS: Automated Evaluation of Retrieval Augmented Generation**, Es, James, Espinosa-Anke, and Schockaert (Intermediate). Defines faithfulness as the share of an answer's claims supported by the context, the model-based version of this lesson's support check. [arxiv.org](https://arxiv.org/abs/2309.15217)
- 📄 **Enabling Large Language Models to Generate Text with Citations**, Gao, Yen, Yu, and Chen (Advanced). A benchmark and metrics for citation quality, including whether each cited passage actually supports its sentence. (link unverified)
- 📄 **Lost in the Middle: How Language Models Use Long Contexts**, Liu et al. (Intermediate). Shows that models use information at the start and end of the context more reliably than in the middle, which matters for where you place sources. [arxiv.org](https://arxiv.org/abs/2307.03172)

## Next

[06.07 — Evaluating RAG](../07-evaluating-rag/README.md)
