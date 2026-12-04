# 06.01 — RAG from Scratch
> Prerequisites: [05.05](../../05-embeddings-vector-search/05-hybrid-search/README.md), [04.04](../../04-llm-apis/04-structured-outputs/README.md) | Time: 1.5 h | Requires: local (Ollama)
> Library versions: sentence-transformers 6.3.0, numpy 2.5.5, ollama 0.6.4

## Learning Objectives

You will be able to:

1. Explain why a language model alone cannot answer questions about private or recent facts, using the closed-book answers from this lesson's run as evidence.
2. Build a complete retrieval-augmented generation (RAG) pipeline with no framework: chunk, embed, store, retrieve, build the prompt, generate, and parse citations.
3. Name the job and the typical failure of each stage, and tell from the output which stage failed.
4. Estimate the token budget of a RAG prompt and explain why retrieving 4 chunks beats pasting all 30 documents into the prompt.
5. Explain why "answer only from the sources" reduces hallucination but does not remove it, and point to the run's unanswerable question as proof.

## Connecting to What You Know

You already know the pattern from web services. A request handler that needs data does not
"remember" the database. It runs a query, gets rows, and renders them into a response template.
**Retrieval-augmented generation (RAG)** is the same shape with a language model as the template
engine: a search step fetches the few passages that matter for this request, the application
pastes them into the prompt, and the model writes the answer from them. You built the search
half in Module 05 (embeddings, cosine similarity, a vector index, hybrid search). You built the
generation half in Module 04 (chat calls, system prompts, structured outputs, context windows).
This lesson wires the two together by hand so you can see every seam.

## The Big Idea (Plain English)

Think of an open-book exam. A student who studied general knowledge for years sits a test about
one company's internal rules. Without the rulebook, the student still writes an answer to every
question, because exams reward writing something. The answers sound confident and are often
wrong: "you have 30 days to return it" is what most shops do, so that is what they write.

Now hand the student the rulebook, but only the four pages most likely to matter, picked by a
librarian who read the question. The student reads those pages, writes the answer, and notes
"see page 3" next to each fact. If the right page is among the four, the answer is usually
right and checkable. If the librarian picked the wrong pages, the student either says "the
pages I got don't cover this" (good) or falls back on general knowledge and guesses (bad). The
instructions on the exam paper ("answer only from the pages; say so if they don't cover it")
push toward the good behaviour.

That is the whole pipeline: the librarian is retrieval, the four pages are the context, the
exam instructions are the prompt, and the student is the model. Most RAG failures are the
librarian's fault, and a smaller number are the student ignoring the instructions.

Where the analogy breaks down: a human student knows when they are guessing. A language model
has no separate signal for "I read this in the sources" versus "this sounds plausible". It
produces the most likely next words given everything in the prompt, so it can mix a real fact
from page 3 with an invented one in the same sentence, and cite page 3 for both. The page
numbers it writes are just more generated text.

## Where You've Seen This

- **Support assistants** on retailer, bank, and software help sites answer from the help center and policy pages, with links to the article they used.
- **Internal knowledge assistants** answer employee questions about HR policies, runbooks, and wikis. The capstone of this course builds one.
- **Chat with your documents** features in office suites and PDF readers retrieve passages from the open file before answering.
- **Search engines with AI answers** retrieve web pages first and then write a summary with numbered citations.

## How It Actually Works

### The problem: the model does not know your facts

A language model learns from a fixed training set, then stops. It has never seen Harbor & Pine
Outfitters' returns policy, which is private, and it cannot know about anything written after
its training data was collected. Ask it anyway and it does not refuse. It produces the most
likely-sounding answer. Step 6 of the run asks the same model the same two questions with and
without sources:

| question | expected | closed book (no sources) | RAG (with sources) |
|---|---|---|---|
| q01: unworn jacket, how long to return? | 60 days from delivery (90 for Pro members) | "30 days from the date of purchase" | "60 days ... starts from the date of delivery. [1]" |
| q27: Cascade filter guarantee, does it include the cartridge? | 2 years, housing only; cartridges not covered | "one year from the date of purchase. The cartridge is not included" | "2-year warranty on the housing ... The cartridge is a consumable part and is not covered" |

Both closed-book answers are fluent and wrong on the number. "30 days" and "one year" are
common industry defaults, which is exactly what a model falls back on. With four retrieved
chunks in the prompt, both numbers are right. This is the gap RAG closes. Fine-tuning the model
on your documents (Module 13) is the other option, but it is slower to update, does not give
you citations, and still lets the model blend in its old defaults.

### Intuition, built step by step

**Step 1: put the facts in the prompt.** The model can only use what is in its context window
(04.07). If the returns policy is in the prompt, the model can copy the number from it. This
works for one short document.

**Step 2: there is too much to paste.** The bundled corpus has 30 documents and 20,217 words.
A rough rule from 03.01 is 1 token ≈ ¾ of a word, so that is about 27,000 tokens on every
question. You need to pick the relevant part, per question.

**Step 3: pick by meaning.** Module 05 showed how: embed each passage once, embed the question,
and take the passages with the highest cosine similarity. That is the "retrieval" in RAG.

**Step 4: cut documents into pieces first.** A whole 2,000-word policy is too long to embed
well (all-MiniLM-L6-v2 reads at most 256 tokens, as 05.01 showed) and too long to paste four
of. So documents are cut into **chunks**: pieces of a few hundred tokens, each embedded and
retrieved on its own.

**Step 5: tell the model how to use the pieces.** Number the chunks, tell the model to answer
only from them, to cite the number of each chunk it used, and to say a fixed sentence when the
chunks do not contain the answer.

**Step 6: check the citations.** Parse the numbers out of the answer and map them back to
documents, so a user (or a test) can see where each claim came from.

### Precise definition: the pipeline in two phases

RAG has an **indexing phase**, run once per document change, and a **query phase**, run on
every question.

```mermaid
flowchart LR
    subgraph "Indexing time (offline, once)"
        D["30 documents<br/>20,217 words"] --> C["chunk<br/>120 words, 20 overlap"]
        C --> E1["embed each chunk<br/>384 numbers"]
        E1 --> S[("in-memory store<br/>matrix 206 x 384<br/>+ chunk metadata")]
    end
    subgraph "Query time (every question)"
        Q["question"] --> E2["embed question"]
        E2 --> R["retrieve top 4<br/>by cosine"]
        S --> R
        R --> P["build prompt<br/>numbered sources + rules"]
        P --> G["LLM generates<br/>answer with [n]"]
        G --> X["parse citations<br/>map [n] to documents"]
    end
```

*What to notice:* the expensive embedding of every chunk happens once, offline; each question
costs one small embedding, one matrix product, and one LLM call.

Each stage has one job and one typical failure:

| stage | job | how it fails | how you spot it |
|---|---|---|---|
| load | turn files into clean text | boilerplate, broken tables, empty scanned pages (06.03) | odd text in chunks |
| chunk | cut text into self-contained pieces | a rule cut in half; two topics in one chunk (06.02) | the right chunk is retrieved but lacks the answer |
| embed | map each chunk to a vector | text past 256 tokens ignored; codes and numbers blurred | right document never scores high |
| retrieve | return the top k chunks | wrong chunks outrank right ones | "right doc retrieved: NO" |
| augment | build the prompt | sources unlabeled, no refusal rule, context too long | answers without citations, invented sources |
| generate | write a grounded answer | ignores the sources, mixes in defaults, wrong citation | answer contradicts the cited chunk |

The lesson's `chunk_document()` uses **fixed-size word windows with overlap**. With chunk size
s = 120 words and overlap o = 20 words, each window starts s − o = 100 words after the previous
one (this step is the **stride**). Window i covers words [100·i, 100·i + 120), clipped to the
document's length n, and the loop stops after the window that reaches the last word. Every
chunk also stores its document name and the heading that covers most of its words, so it can
be cited as `warranty-policy.md > Coverage periods`.

Retrieval is the brute-force cosine search from 05.02: the store keeps a matrix M of shape
(206, 384) whose rows are unit-length chunk vectors. For a unit-length question vector q of
shape (384,), the scores are M · q, one cosine per chunk, and the top 4 are the context.

```python
scores = matrix @ q  # (206, 384) @ (384,) -> (206,)
top = np.argsort(-scores)[:4]  # indices of the 4 highest cosines
```

### Worked example by hand: windows over a 250-word document

Size 120, overlap 20, stride 100, n = 250.

| window | start | end = min(start + 120, 250) | words | repeated from previous |
|---|---|---|---|---|
| 0 | 0 | 120 | 120 | 0 |
| 1 | 100 | 220 | 120 | 20 (words 100–119) |
| 2 | 200 | 250 | 50 | 20 (words 200–219) |

Window 2 reaches word 250, so the loop stops. The document becomes 3 chunks and 290 stored
words for 250 real ones: 16% duplication. A sentence that starts at word 110 and ends at word
125 is cut by window 0's boundary but sits whole inside window 1, because window 1 starts at
word 100. That is the reason for overlap. Over the whole corpus, step 2 reports 206 chunks with
a mean of 114 words. The shortest is 37 words: the last window of a document is often short.

### Prompt anatomy

`build_prompt()` produces two messages. The **system message** holds the rules, which stay the
same for every question:

1. **Role:** "You are a support assistant for Harbor & Pine Outfitters."
2. **Grounding rule:** "Answer only from the numbered sources ..., not from your own knowledge."
3. **Citation rule:** "Cite the source of every fact with its number in square brackets, like [2]."
4. **Refusal rule:** "If the sources don't contain the answer, say 'I don't know based on the documents.'" An exact sentence lets code detect a refusal with a string match.

The **user message** holds the data that changes per question: a `Sources:` block with each
chunk as `[i] <doc> > <section>` followed by its text, then the question, then a length
instruction ("Answer in 1 to 3 sentences, citing sources like [1]."). Putting the question
after the sources follows the advice from 04.07: instructions and the question near the end of
a long prompt get used more reliably.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Application
    participant V as Vector store
    participant L as LLM
    U->>A: question
    A->>V: embed question, search top 4
    V-->>A: 4 chunks + scores (about 10 ms)
    A->>L: system rules + numbered sources + question
    L-->>A: answer text with [n] markers (7 to 10 s on CPU)
    A->>A: parse [n], map to doc > section
    A-->>U: answer + cited documents
```

*What to notice:* retrieval takes about 10 ms and generation takes 7 to 10 seconds in this
run, so on a CPU the LLM call is about 99.9% of the latency.

### Worked example: the token budget of four chunks

Use the rule 1 token ≈ 4 characters ≈ ¾ of a word (03.01). For q01:

| part | size | estimated tokens |
|---|---|---|
| system message | 333 characters | 333 / 4 ≈ 83 |
| 4 chunks | 4 × 114 words = 456 words | 456 / 0.75 = 608 |
| 4 source headers (`[1] care-guide-down-jacket.md > Water resistance`) | about 50 characters each | 4 × 12 ≈ 48 |
| question | 94 characters | ≈ 24 |
| "Sources:" and the length instruction | 10 words + 1 | ≈ 15 |
| **total** | | **≈ 778** |

The provider reported **817 input tokens** for q01. The difference of about 40 tokens is the
chat template (role markers around each message) and the fact that file names and numbers
tokenize into more pieces than ordinary words. The other questions used 710 to 889 input
tokens. The answer is capped at 250 output tokens; q01 used 33.

Compare **context stuffing**, pasting all documents into every prompt: about 27,000 tokens,
roughly 33 times the RAG prompt. That has three costs. Every question pays to process all of it
(time on a CPU, money with a cloud API). It may not fit at all: Ollama runs models with a
default context length much smaller than the model's maximum unless you raise `num_ctx`
(04.07), and text past the limit is dropped. And models use facts in the middle of a long
prompt less reliably than facts near the start or end, so more text can mean worse answers.
Stuffing is reasonable when the whole corpus is small (a few thousand tokens) and stable. RAG
is the answer when it is not.

### Reading the real results honestly

Step 5 runs five golden questions, one of each type. The detailed answers are in "Run It".

| id | type | right doc retrieved | answer quality | citation |
|---|---|---|---|---|
| q01 | lookup | NO (by the golden label) | correct "60 days from delivery", misses "90 days for Pro members" | [1], which is the wrong source |
| q27 | table | NO (by the golden label) | correct "2 years, housing", then contradicts itself | [1], a source that does state the rule |
| q28 | multi_doc | yes | correct coverage part, misses the 3 to 4 week repair time | none |
| q34 | conflict | yes | correct: the holiday window applies | [1] |
| q37 | unanswerable | n/a | **invented a 5% student discount** | [1], which says nothing about students |

What each row teaches:

- **q01: right answer, wrong citation.** The golden label says the answer is in `returns-policy.md`, which was not retrieved. The four chunks came from the jacket care guide (two), the holiday notice, and the FAQ. Source [4], the FAQ chunk, does contain "Unused items in their original condition can be returned within 60 days of delivery", so the model copied a real fact. But it cited [1], a care-guide chunk about water resistance. The "90 days for Pro members" part lives only in the returns policy, so it is missing. The FAQ chunk also shows a chunking problem: it starts with "them. Do you ship outside the United States?" and runs into the returns section, so one chunk mixes two topics and scored only 0.478, rank 4.
- **q27: a partly right answer from an unlabeled source.** The golden label points to the warranty table, which was not retrieved. The care guide that was retrieved says "The housing is covered by the warranty for 2 years. Cartridges are a consumable part and are not covered." The model got that right, but added "which includes the filter element", which the care guide does not say (it says the Repair Center does not repair the filter element). A real fact and an invented one in the same sentence.
- **q28: grounded but uncited.** The answer matches the warranty policy almost word for word ("a pole that breaks under normal use is usually a defect") but has no [n] markers, so `extract_citations()` returns an empty list. The repair time comes from a second document, `repair-services.md`, and is missing: a multi-document question needs both documents in the top 4.
- **q34: the success case.** The holiday notice was retrieved and overrides the standard window, and the answer says so with a citation.
- **q37: hallucination with a citation.** No document mentions student discounts. The model said "Members who are college students receive a 5% discount on all purchases" and put [1] in front, pointing at the loyalty program's "Earning points" section. It did not say the refusal sentence. This is the single most important result in the lesson: the grounding rule reduced invention on four questions and failed on the one where nothing relevant was retrieved.

The run used qwen2.5:1.5b, a smaller model than the course default qwen2.5:3b. Larger models
generally follow instructions like "say exactly this sentence" and "cite every fact" more
reliably, but this run did not measure that; Experiment 4 lets you check. The failure types
themselves (retrieval miss, wrong citation, missing citation, blended facts, invention) are the
everyday failures of production RAG at any model size, and 06.02 to 06.07 address them one by one.

### Why "answer only from the sources" reduces but does not remove hallucination

The model does not execute the grounding rule as a constraint. The rule is more text in the
prompt, and it shifts which continuations are likely. When a source contains a sentence that
answers the question, copying it is the most likely continuation, and the rule makes that even
more likely. When no source fits (q37), the model must choose between the refusal sentence and
a plausible answer shaped like the sources ("Members ... receive a ... discount"). Training on
helpful conversations pushes toward answering. The retrieved loyalty chunk, full of words like
"members", "discount", and "purchases", makes an invented answer look even more like the
context. That is why retrieval quality and refusal behaviour are linked: irrelevant context
does not leave the model neutral, it gives it material to improvise with.

Mitigations, each covered later: retrieve better (06.02 to 06.05), refuse when the best score
is below a threshold so the model never sees irrelevant chunks (05.02 showed score
thresholds), check each claim against its cited chunk after generation (06.06), and measure
faithfulness on a golden set (06.07).

### Parsing citations

The regular expression `\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]` matches a bracket that contains only
numbers separated by commas, with optional spaces. `extract_citations()` then splits each match
on commas, drops numbers outside 1..n (an invented source), and returns the sorted unique set.

| answer text (n = 4) | matches | numbers | result |
|---|---|---|---|
| `Yes [2][1]. Also [2, 7].` | `2`, `1`, `2, 7` | 2, 1, 2, 7 | 7 > 4 is dropped → [1, 2] |
| `See [ 3 ] and [note].` | ` 3 ` (`[note]` has no digits) | 3 | [3] |
| `... usually a defect.` (q28) | none | none | [] |
| `[1] Yes, Harbor & Pine offers ...` (q37) | `1` | 1 | [1] |

The last row is the warning: a citation proves only that the model wrote a number. Whether the
cited chunk supports the claim is a separate check (06.06).

### Why it is designed this way

- **Why retrieve instead of fine-tune?** Retrieval updates the moment a document changes (re-embed one file), gives citations, and keeps private data out of model weights. Fine-tuning changes style and format well but is a poor way to add facts that change.
- **Why chunks and not whole documents?** A whole document is too long for the embedding model's 256-token window and too long to paste four of. A chunk of 100 to 300 tokens is small enough to be about one thing.
- **Why numbered sources?** A short number is easy for the model to copy and easy for code to parse back. File names in the answer would be longer, error-prone, and harder to validate.
- **Why temperature 0?** The same sources should produce the same answer, which makes the pipeline testable and debuggable (03.07).
- **Why an exact refusal sentence?** Code can detect it with a substring check, so the application can show a fallback (a search link, a human handoff) instead of an answer.

### Variants and related ideas

- **Structured answers.** Ask for JSON like `{"answer": ..., "citations": [2, 4]}` with the structured-output technique from 04.04, so citations do not need a regular expression.
- **Hybrid retrieval** (05.05) and **re-ranking** (06.04) improve the "retrieve" stage. **Query rewriting** (06.05) improves the question before retrieval.
- **Smarter chunking** (06.02) and **document loaders** (06.03) improve the indexing stage.
- **Agentic RAG** (Module 08): the model decides when to search and what to search for, possibly several times per question.
- **Frameworks** (06.08) package these same stages behind interfaces. After this lesson you know what each one hides.

### Failure modes and limits

- **Retrieval miss:** the answer is not in the top k. The model either refuses (good) or invents (q37). Recognise it by checking the retrieved documents, not the answer.
- **Partial retrieval** on multi-document questions: one half of the answer is missing (q28).
- **Wrong or missing citations:** a correct answer with a citation to an unrelated chunk (q01), or no citation at all (q28).
- **Blended facts:** a sentence that mixes a source fact and a model default (q27).
- **Conflicting sources:** two documents disagree (an old policy and a holiday notice). The model needs dates or precedence rules in the chunks to choose correctly.
- **When not to use RAG:** the corpus fits comfortably in the prompt and rarely changes (stuff it), or the task needs reasoning over every document at once ("summarize all 30 policies"), which top-k retrieval cannot do.

### Check your understanding

1. A document has 330 words. With size 120 and overlap 20, how many chunks does `word_windows` produce, and how many words does the last one have?

<details><summary>Answer</summary>

Stride 100. Windows: (0, 120), (100, 220), (200, 320), (300, 330). The third window ends at 320, before the last word, so a fourth window starts at 300 and ends at 330. Four chunks; the last has 30 words.

</details>

2. In the run, q01's answer was correct but its citation was wrong. Which source should it have cited, and why did the golden metric still say "right doc retrieved: NO"?

<details><summary>Answer</summary>

Source [4], the FAQ chunk, contains the 60-day sentence. The golden label lists only `returns-policy.md` as the source document, and the FAQ is a different file, so the document-level check counts it as a miss even though the fact was in the context.

</details>

3. Why did the model invent a student discount for q37 despite the instruction to answer only from the sources?

<details><summary>Answer</summary>

Nothing relevant was retrieved, and the instruction is only more prompt text, not a hard constraint. The retrieved loyalty chunk contained similar words ("members", "discount"), which made a plausible-sounding answer likely. A small model (1.5B parameters) also follows the exact refusal instruction less reliably.

</details>

4. Estimate the input tokens for a RAG prompt with 6 chunks of 150 words, a 300-character system message, and a 100-character question.

<details><summary>Answer</summary>

Chunks: 900 words / 0.75 = 1,200 tokens. System: 300 / 4 = 75. Question: 100 / 4 = 25. Headers and instructions: about 6 × 12 + 15 = 87. Total about 1,390 tokens, plus a few dozen for the chat template.

</details>

5. What does `extract_citations("See [3], [3, 9] and [0].", 5)` return?

<details><summary>Answer</summary>

[3]. The matches give 3, 3, 9, and 0. 9 and 0 are outside 1..5 and are dropped, and the duplicate 3 is counted once.

</details>

## Code Walkthrough

- **Constants:** `CHUNK_WORDS = 120`, `OVERLAP_WORDS = 20`, `TOP_K = 4`, `MAX_ANSWER_TOKENS = 250`, and the exact `I_DONT_KNOW` sentence. `SYSTEM_PROMPT` holds the role, grounding, citation, and refusal rules. `CLOSED_BOOK_PROMPT` holds only the role.
- **`word_windows()`:** the (start, end) spans with stride `size - overlap`. It raises `ValueError` unless `0 <= overlap < size`, because an overlap equal to the size would never advance.
- **`chunk_document()`:** walks the lines, tracks the current Markdown heading, drops the `#` markers, then labels each window with its most common heading via `Counter(...).most_common(1)`. Chunk ids are `<doc>#<i>`.
- **`InMemoryVectorStore`:** normalizes the embedding matrix once in `__init__`; `search()` normalizes the question vector and returns the top k `(Passage, score)` pairs from one `matrix @ q`.
- **`build_prompt()`:** returns `[Message.system(...), Message.user(...)]` with numbered `[i] doc > section` blocks, the question, and the length instruction.
- **`extract_citations()`:** the `CITATION` regular expression plus range filtering and de-duplication.
- **`answer_question()`:** retrieve, build, `llm.chat(messages, temperature=0, max_tokens=250)`, parse; it times retrieval and generation separately with `time.perf_counter()` and keeps `reply.usage` for the token counts.
- **`closed_book()`:** the same model and question with no sources, for step 6.
- **`main()`:** steps 1 to 6. It accepts `provider`, `embedder`, and `questions` so `test_lesson.py` can run it with `FakeLLM` and a fake embedder, with no network.

## Run It

```bash
ollama pull qwen2.5:3b   # once; the course default model
uv run python modules/06-rag/01-rag-from-scratch/main.py
```

Output (captured in CI with Ollama qwen2.5:1.5b, a smaller model than the course default
qwen2.5:3b, and all-MiniLM-L6-v2 embeddings, on a 4-core CPU; trimmed, `...` marks dropped
lines; your answers and timings will differ):

```text
[Step 1] Load the company documents
------------------------------------------------------------------------
  documents                    30
  total words                  20,217

[Step 2] Chunk: 120-word windows, 20-word overlap
------------------------------------------------------------------------
  chunks                       206
  words per chunk (mean / min) 114 / 37
  sample chunk id              account-data-deletion.md#1
  sample chunk section         How to request deletion
  ...

[Step 3] Embed the chunks into an in-memory store
------------------------------------------------------------------------
  embedder                     sentence-transformers/all-MiniLM-L6-v2
  matrix shape (chunks, dims)  (206, 384)
  embedding time               5286 ms

[Step 4] One question end to end: retrieve, augment, generate
------------------------------------------------------------------------
  question                     I bought a jacket online and never wore it, tags still on. How long do I have to send it back?
  source  doc                        section                         score
  ------  -------------------------  ------------------------------  -----
  [1]     care-guide-down-jacket.md  Water resistance                0.531
  [2]     care-guide-down-jacket.md  Drying                          0.492
  [3]     holiday-returns-2026.md    Examples                        0.488
  [4]     faq.html                   How long do I have to return s  0.478

  The prompt sent to the model (long lines shortened):
  --- system ---
  You are a support assistant for Harbor & Pine Outfitters, an outdoor gear retailer. Answer only from...
  --- user ---
  Sources:
  
  [1] care-guide-down-jacket.md > Water resistance
  covered by the warranty. Storage Store the jacket uncompressed, on a wide hanger or loosely folded o...
  ...
  [4] faq.html > How long do I have to return something?
  them. Do you ship outside the United States? We ship to Canada, the United Kingdom, the European Uni...
  
  Question: I bought a jacket online and never wore it, tags still on. How long do I have to send it b...
  Answer in 1 to 3 sentences, citing sources like [1].

  provider / model             ollama / qwen2.5:1.5b
  answer:
    You have 60 days to return the jacket if it is unused and in its original condition. This period starts from the date of delivery. [1]
  cited [1]                    care-guide-down-jacket.md > Water resistance
  retrieval time               9.9 ms
  generation time              8350 ms
  tokens                       817 in / 33 out

[Step 5] 5 golden questions of different types
------------------------------------------------------------------------
  ...
  [q27, table] How long is the Cascade filter guaranteed, and does that include the cartridge inside?
    expected                   2 years, covering the housing only; cartridges are not covered.
    answer:
      The Cascade Water Filter is covered by a 2-year warranty on the housing, which includes the filter element. The cartridge is a consumable part and is not covered under warranty. [1]
    cited [1]                  care-guide-water-filter.md > Care Guide: Cascade Water Filter
    right doc retrieved        NO
    time retrieve / generate   14.0 ms / 6772 ms
    tokens                     710 in / 40 out

  [q28, multi_doc] A pole on my 3-year-old Ridgeline snapped while I was setting it up. Is that covered, and how long will the fix take?
    expected                   Yes, Ridgeline poles are covered for 5 years and a pole breaking under normal use is usually a defect. Warranty repairs take 3 to 4 weeks from when the item reaches the Repair Center (about one week more if dropped at a store other than Cedar Harbor).
    answer:
      Yes, the pole on your 3-year-old Ridgeline is covered. The pole has 5 years of coverage, and a pole that breaks under normal use is usually a defect. The Repair Center will replace the section.
    cited sources              none
    right doc retrieved        yes (warranty-policy.md)
    ...

  [q34, conflict] I bought a down jacket as a gift on November 20, 2026 and it hasn't been worn. Can I still return it on January 25, 2027?
    ...
    answer:
      Yes, you can return the Basecamp Down Jacket as a gift on November 20, 2026, because it was purchased between November 1, 2026, and December 24, 2026, and the extended return window applies until January 31, 2027. [1]
    cited [1]                  holiday-returns-2026.md > Examples
    right doc retrieved        yes (holiday-returns-2026.md)
    ...

  [q37, unanswerable] Do you give a discount to college students?
    expected                   The documents do not say.
    answer:
      [1] Yes, Harbor & Pine offers a discount to college students. Members who are college students receive a 5% discount on all purchases. This discount is available on all Harbor & Pine products and is applied automatically at checkout.
    cited [1]                  loyalty-program-terms.md > Earning points
    right doc retrieved        n/a (no document answers this)
    time retrieve / generate   8.9 ms / 7885 ms
    tokens                     794 in / 48 out

  id   type          right doc retrieved  citations  said 'I don't know'
  ---  ------------  -------------------  ---------  -------------------
  q01  lookup        NO                   [1]        no
  q27  table         NO                   [1]        no
  q28  multi_doc     yes                  -          no
  q34  conflict      yes                  [1]        no
  q37  unanswerable  n/a                  [1]        no
  ...

[Step 6] Closed book vs RAG: the same model without retrieval
------------------------------------------------------------------------

  [q01] I bought a jacket online and never wore it, tags still on. How long do I have to send it back?
    expected                   60 days from delivery for a full refund (90 days for Pro members).
    closed book (no sources)   You have 30 days from the date of purchase to return the jacket.
    RAG (with sources)         You have 60 days to return the jacket if it is unused and in its original condition. This period starts from the date of delivery. [1]

  [q27] How long is the Cascade filter guaranteed, and does that include the cartridge inside?
    expected                   2 years, covering the housing only; cartridges are not covered.
    closed book (no sources)   The Cascade filter is guaranteed for one year from the date of purchase. The cartridge is not included in the warranty.
    RAG (with sources)         The Cascade Water Filter is covered by a 2-year warranty on the housing, which includes the filter element. The cartridge is a consumable part and is not covered under warranty. [1]
  ...
```

## Experiment

1. Set `TOP_K` to 8 and rerun. Does q01 now retrieve `returns-policy.md` and mention the 90 days for Pro members? Does q37 still invent a discount? Compare the input token counts.
2. Remove the refusal sentence from `SYSTEM_PROMPT` and rerun q37. Then go the other way: add "If no source mentions the topic of the question, reply only with the sentence ..." and see whether the model refuses.
3. Change `CHUNK_WORDS` to 60 and 250 (keep the overlap at about a sixth). Which questions change their retrieved documents? 06.02 measures this properly.
4. Switch the model to `qwen2.5:3b` (or a cloud provider through `.env`) and rerun. Count wrong citations and refusals compared with the run above.
5. Put the question before the sources in `build_prompt()` and rerun. Do the answers or citations change?

## Exercises

Open `exercises.py`.

1. **Easy:** `chunk_words(text, size, overlap)`: fixed-size word windows with overlap, no trailing chunk made only of repeated words, `ValueError` on bad arguments.
2. **Medium:** `build_prompt(question, passages)`: the system rules (including the exact refusal sentence) and a user message with numbered sources, a `(no sources found)` line when the list is empty, and the question.
3. **Hard:** `extract_citations(answer, n_sources)`: recognise `[2]`, `[1][3]`, `[2, 4]`, and `[ 3 ]`; ignore out-of-range numbers and non-citations like `[note]` and `[2a]`.

```bash
uv run pytest modules/06-rag/01-rag-from-scratch --target=exercises
```

## Common Pitfalls

- **Judging RAG by the answer alone.** q01 looked right and cited the wrong chunk. Always log the retrieved chunks next to the answer; most failures are retrieval failures.
- **Trusting a citation because it exists.** q37 cited [1] for an invented discount. A citation is generated text until you verify it (06.06).
- **No refusal path.** Without an exact "I don't know" sentence, a model answers every question, and code cannot detect when it should not have.
- **Losing metadata during chunking.** If a chunk does not carry its document and section, you cannot cite it, filter it, or debug it.
- **Overlap equal to or larger than the chunk size.** The window never advances. `word_windows()` raises `ValueError` for this reason.
- **Stuffing everything "because the context window is big".** It costs about 33 times more tokens here, may be truncated silently by a small `num_ctx`, and buries the relevant passage in the middle.

## Industry Reality Check

- **Established:** RAG as the default way to answer questions over private or changing documents; chunk, embed, retrieve top k, prompt with numbered sources; temperature 0 for factual answers; logging retrieved chunks with every answer.
- **Emerging:** structured citation outputs checked automatically against the sources, agentic retrieval where the model issues its own searches, and very long context windows used for small corpora instead of retrieval.
- **Likely hype:** "RAG eliminates hallucination". This lesson's run produced an invented discount with a citation. RAG makes answers checkable and much more often correct; it does not make them guaranteed.

## Key Takeaways

- RAG = retrieve relevant chunks, put them in the prompt as numbered sources, and ask the model to answer only from them with citations.
- Indexing (load, chunk, embed, store) happens once; each query costs one embedding, one matrix product, and one LLM call, which dominates latency.
- Four 114-word chunks made an 817-token prompt; pasting the whole corpus would be about 27,000 tokens.
- Closed book, the model gave fluent wrong numbers (30 days, one year); with sources it gave the right ones.
- Grounding instructions reduce but do not remove hallucination: with nothing relevant retrieved, the model invented a 5% student discount and cited a source for it.

## Go Deeper

- 📄 **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks**, Lewis et al., 2020 (Advanced). The paper that named RAG and showed retrieval plus generation beating a model that relies on its weights alone. [arxiv.org](https://arxiv.org/abs/2005.11401)
- 📄 **Lost in the Middle: How Language Models Use Long Contexts**, Liu et al., 2023 (Intermediate). Measures why facts in the middle of a long prompt get used less, the main argument against context stuffing. [arxiv.org](https://arxiv.org/abs/2307.03172)
- 📄 **Introducing Contextual Retrieval**, Anthropic (Intermediate). A practical account of where chunk-based RAG loses context and how adding a short description to each chunk improves retrieval. [anthropic.com](https://www.anthropic.com/news/contextual-retrieval)

## Next

[06.02 — Chunking Strategies, Measured](../02-chunking-strategies/README.md)
