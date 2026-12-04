# 06.08 — The Same Pipeline with LangChain
> Prerequisites: [06.07](../07-evaluating-rag/README.md) | Time: 1.5 h | Requires: local (Ollama)
> Library versions: langchain-core 1.9.0, langchain-text-splitters 1.2.0, langchain-ollama 1.2.0, ollama 0.6.4, sentence-transformers 6.3.0

## Learning Objectives

You will be able to:

1. Name the pieces a RAG framework abstracts (documents, splitters, embeddings, vector stores, retrievers, prompt templates, runnables) and map each one to the code you wrote by hand in 06.01 to 06.07.
2. Compose a RAG chain with LCEL (the `|` operator, a dict of parallel branches, `RunnablePassthrough`) and explain what each step receives and returns.
3. Wrap the course's `EmbeddingProvider` in a LangChain `Embeddings` adapter, and wrap any `LLMProvider` as a `Runnable`.
4. Trace `RecursiveCharacterTextSplitter` by hand and explain why it produces different chunks from a fixed-window splitter.
5. Compare a hand-built and a framework pipeline honestly on quality, latency, and lines of code, inspect the exact prompt a framework sends, and decide when a framework is worth it.

## Connecting to What You Know

You have probably written a small HTTP server by hand once, then moved to a web framework. The
framework did not make requests faster or answers better. It gave you standard interfaces
(request, response, middleware, router) so components from different authors fit together, and it
hid the wiring. It also hid things you sometimes need to see: the exact headers sent, the default
timeouts, the order middleware runs in.

**LangChain** is that kind of framework for LLM applications. Its `Document` is a request object,
its `Runnable` is the middleware interface, and `|` builds the pipeline the way a router chains
handlers. You built every piece of a RAG pipeline by hand in this module. Now you rebuild the same
pipeline with the framework and compare them, with the same documents, the same model, the same
`k`, and the same prompt text.

## The Big Idea (Plain English)

Think of cooking a meal from scratch, then cooking the same meal with a meal kit. The kit comes
with pre-cut vegetables, measured spices, and a recipe card with numbered steps. The dish is the
same dish. The kit saves you chopping and measuring, and anyone who knows the kit's format can
follow any recipe in it. Swapping one ingredient for another (a different sauce, a different
store) is easy, because every kit uses the same format.

The kit also makes choices for you: how small the vegetables are cut, how much salt is in the spice
pack, what "medium heat" means. If you have never cooked the dish from scratch, you do not know
those choices exist. If you have, you can open the spice pack and check. That is why this course
built RAG by hand first: you know every step, so you can see what the framework decided.

Where the analogy breaks down: meal kits rarely change format. Frameworks for LLM applications
change quickly, and code written against one major version may need changes for the next. And
unlike a kit, a framework adds code you have to debug: when something breaks, the error comes
from deep inside layers you did not write.

## Where You've Seen This

- **Prototypes and internal tools** often start with LangChain or a similar framework, because loaders, splitters, and vector-store integrations for dozens of systems are one import away.
- **Teams moving between providers** use a framework's uniform chat-model and vector-store interfaces to switch from a local model to a hosted one, or from an in-memory store to a database, with little code change.
- **Production teams** often keep a framework for some pieces (document loaders, splitters) and write the core request path themselves, so they control prompts, retries, and logging.
- **Agent frameworks** (Module 08 uses LangGraph) build on the same Runnable interface you meet in this lesson.

## How It Actually Works

### The problem: the same pipeline, written many times

Every RAG system needs the same steps: load documents and keep their metadata, split them, embed
the chunks, store the vectors, search, fill a prompt, call a model, and parse the reply. In 06.01
to 06.07 you wrote each step by hand. That was the point: you know what each one does. But every
team writing these steps again produces slightly different interfaces, so nothing is
interchangeable. Swapping the in-memory index for a database, or the local model for a hosted one,
means rewriting glue code.

A framework standardizes the interfaces between the steps. The price is a dependency that
changes often, defaults you did not choose, and a layer between you and the prompt.

### Intuition, built step by step: the pieces

**Step 1: a document with metadata.** `Document(page_content=text, metadata={"source": name})`.
The course's `Passage` had `doc`, `section`, `text`, and `id` fields. LangChain uses one text field
and a free-form metadata dict that every later step passes along.

**Step 2: a splitter.** A **text splitter** takes documents and returns smaller documents, copying
the metadata onto every chunk. `RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)`
replaces the hand-built `chunk_text()`.

**Step 3: an embeddings interface.** LangChain's `Embeddings` is an interface with two methods:
`embed_documents(texts) -> list of vectors` and `embed_query(text) -> vector`. The course's
`EmbeddingProvider` has one method, `embed(texts)`. Two separate methods exist because some models
embed queries and documents differently (06.05's asymmetric models).

**Step 4: a vector store.** `InMemoryVectorStore(embedding=...)` stores documents with their
vectors and ranks them by cosine similarity: the same job as `DenseIndex` from Module 05.

**Step 5: a retriever.** `store.as_retriever(search_kwargs={"k": 4})` wraps the store as a
**retriever**: an object that takes a query string and returns a list of documents. Retrievers are
interchangeable: a keyword retriever, a hybrid retriever, or a re-ranking retriever has the same
interface.

**Step 6: a prompt template.** `ChatPromptTemplate.from_messages([("system", ...), ("human",
"Sources:\n{context}\n\nQuestion: {question}")])` turns a dict with `context` and `question` into a
list of chat messages.

**Step 7: runnables and LCEL.** Every piece above is a **Runnable**: an object with `invoke(input)`
(plus `batch`, `stream`, and async versions). The **LangChain Expression Language (LCEL)** composes
runnables with `|`: `a | b` is a new runnable that calls `a`, then passes its output to `b`, like a
shell pipe or middleware chain. Two conversions happen automatically:

- A **dict** of runnables becomes a `RunnableParallel`: it gives the *same* input to every branch and returns a dict of their outputs.
- A plain **function** becomes a `RunnableLambda`.

The lesson's chain:

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | tap
    | llm
    | StrOutputParser()
)
```

```mermaid
flowchart LR
    Q["question (str)"] --> P{{"RunnableParallel"}}
    P --> R["retriever<br/>str to list of Document"] --> FD["format_docs<br/>list of Document to str"]
    P --> PT["RunnablePassthrough<br/>str to the same str"]
    FD --> D["dict: context, question"]
    PT --> D
    D --> T["ChatPromptTemplate<br/>dict to PromptValue"]
    T --> TAP["tap (RunnableLambda)<br/>prints, passes through"]
    TAP --> M["ChatOllama<br/>PromptValue to AIMessage"]
    M --> O["StrOutputParser<br/>AIMessage to str"]
```

*What to notice:* the question string enters once and is used twice, as the search query and as
the `{question}` slot. Every arrow has a type, and a type mismatch at any arrow fails only at
`invoke()` time.

The run printed the composed steps as `RunnableParallel | ChatPromptTemplate | RunnableLambda |
ChatOllama | StrOutputParser`.

### Mapping the hand-built pipeline to the framework

| step | hand-built (this module) | LangChain |
|---|---|---|
| record | `Passage(doc, section, text, id)` | `Document(page_content, metadata)` |
| split | `chunk_text()`: fixed 700-character windows cut at a space, 100 overlap | `RecursiveCharacterTextSplitter(700, 100)` |
| embed | `EmbeddingProvider.embed()` | `Embeddings.embed_documents()` / `embed_query()` via the adapter |
| index and search | `DenseIndex.search(question, k)` | `InMemoryVectorStore` + `as_retriever(search_kwargs={"k": 4})` |
| prompt | f-string `USER_TEMPLATE.format(...)` + `Message.system()` | `ChatPromptTemplate.from_messages()` |
| model call | `llm.chat(messages, temperature=0.0)` | `ChatOllama(temperature=0)` |
| parse | `reply.content.strip()` | `StrOutputParser()` |
| composition | ordinary function calls | LCEL `|` |

### The adapter, again

The course's embedding models expose `embed(texts)`. LangChain's vector stores call
`embed_documents()` and `embed_query()`. Rather than change either side, the lesson writes an
**adapter**: a small class that implements the interface the framework expects by calling the
interface you already have. It is the same pattern you used for providers in 04.01, and the same
design reason: the code that depends on an interface should not care which implementation it got.

```python
class EmbeddingsAdapter(Embeddings):
    def __init__(self, inner: EmbeddingProvider) -> None:
        self.inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed([text])[0]
```

Because of the adapter, both pipelines use the very same `all-MiniLM-L6-v2` model, and nothing
extra is downloaded. `provider_as_runnable()` is the adapter in the other direction: it wraps any
course `LLMProvider` as a `RunnableLambda`, so the chain also runs with `FakeLLM` in tests or with
a cloud provider.

### RecursiveCharacterTextSplitter, step by step

The algorithm, with `chunk_size` measured in characters (`len`) and the default separator list
`["\n\n", "\n", " ", ""]` (paragraph break, line break, space, and "between any two characters"):

1. Pick the first separator in the list that occurs in the text.
2. Split the text on it. By default the separator is kept, attached to the start of the following piece.
3. For each piece: if it is shorter than `chunk_size`, keep it for merging. If it is too long, first merge and emit the short pieces collected so far, then **recurse** on the long piece with the remaining, finer separators.
4. **Merge** consecutive short pieces greedily: keep adding pieces while the total length stays at or below `chunk_size`. When the next piece would not fit, emit the current chunk (whitespace stripped).
5. **Overlap**: after emitting, drop pieces from the front of the current chunk until the remainder is at most `chunk_overlap` characters *and* the next piece fits with it. The pieces left over start the next chunk.

**Worked example by hand.** Text: `Returns take 60 days.` + blank line + `Pro members get 90 days.` +
blank line + `Gift cards never expire.`, with `chunk_size=50` and `chunk_overlap=30`.

1. `"\n\n"` occurs, so split on it, keeping the separator on the following piece:
   - piece 1: `Returns take 60 days.` → 21 characters
   - piece 2: `\n\nPro members get 90 days.` → 2 + 24 = 26 characters
   - piece 3: `\n\nGift cards never expire.` → 2 + 24 = 26 characters

   All three are shorter than 50, so no recursion.
2. Merge: piece 1 (total 21). Add piece 2: 21 + 26 = 47 ≤ 50, keep it. Add piece 3: 47 + 26 = 73 > 50, so emit chunk 1 = piece 1 + piece 2, which is 47 characters.
3. Overlap: the current total 47 is above 30, so drop piece 1 → total 26. Now 26 ≤ 30, but 26 + 26 = 52 > 50, so piece 3 would not fit with piece 2: drop piece 2 too → total 0.
4. Add piece 3 and emit it at the end: chunk 2 = `Gift cards never expire.` (24 characters after stripping).

Result: two chunks, each made of whole paragraphs, and **no overlap at all**, although
`chunk_overlap=30` was requested. Overlap is made of whole pieces, and only when they fit. Now
lower `chunk_size` to 20. Piece 1 (21 characters) is too long, so the splitter recurses on it with
`["\n", " ", ""]`. There is no line break, so it splits on spaces into `Returns`, ` take`, ` 60`,
` days.` (7, 5, 3, 6 characters) and merges them: 7 + 5 + 3 = 15, and adding 6 would make 21 > 20,
so it emits `Returns take 60` and then `days.`. The sentence is cut in the middle, which is what a
character limit does when a paragraph is too long.

**Compared with the hand-built splitter.** `chunk_text()` slides a fixed 700-character window,
cuts at the last space in the second half of the window, and always overlaps the next window by
about 100 characters. It ignores paragraphs. The recursive splitter prefers paragraph breaks, so
its chunks end where paragraphs end and are often shorter than 700 characters, which makes more
chunks: 216 against 201 in the run. Neither splitter knows about Markdown headings, so a heading
can end up at the end of one chunk, cut off from its section. You can see that in the printed
prompt: source [1] for q01 ends with a dangling `## Water resistance` heading, and source [2]
ends with `### My zipper broke. Is that covered?`, a heading whose answer is in the next chunk.
06.02 and 06.03 split by section instead.

### Seeing the final prompt

A framework builds the final prompt for you, and nothing prints it by default. The lesson adds a
**tap**: a `RunnableLambda` between the prompt template and the model that prints the prompt value
the first time and passes it through unchanged. Its output shows three things you would otherwise
have to trust:

- The system and human messages are rendered as `System: ...` and `Human: ...` in the printed string form. The model receives them as separate chat messages with roles.
- The `{context}` slot holds four numbered sources with their file names, exactly as `format_docs()` produced them.
- What actually reached the model for q01: a down-jacket drying section, the FAQ (which holds the answer), a holiday-returns example list, and a section of the domestic shipping policy.

When an answer looks wrong, the first debugging question is always "what did the model actually
see?". With a hand-built pipeline you print the string you built. With a framework you need a tap,
a callback, or a tracing tool (Module 12).

### What the run measured

Step 5, on 10 questions (8 answerable, 2 unanswerable):

| metric | hand-built | LangChain |
|---|---|---|
| recall@4 (doc hit, n = 8) | 100% | 88% |
| refusal accuracy (n = 2) | 1/2 | 2/2 |
| token F1 vs reference | 0.44 | 0.40 |
| mean latency per question | 7.95 s | 6.46 s |
| chunks | 201 | 216 |
| lines of pipeline code | 30 | 31 |

Reading it honestly:

- **Retrieval** differs by one question: the hand-built pipeline found a right document for 8 of 8, LangChain for 7 of 8. The model, `k`, and embeddings are identical, so the only cause is where the two splitters cut the text. This says nothing general about either splitter; on another corpus the result could reverse.
- **Refusals:** the hand-built pipeline answered one of the two unanswerable questions instead of refusing; LangChain refused both. Same model, same prompt text, different chunks in the context. Two questions are far too few to call this a difference between the pipelines.
- **Token F1** 0.44 against 0.40 on 8 answers is within noise (06.07).
- **Latency:** LangChain was faster on 9 of the 10 questions and tied on q02 (7.2 s each), 1.5 s faster on average. Part of the gap is one outlier: q38 took 13.1 s through the hand-built pipeline and 4.2 s through LangChain. Without q38, the printed per-question times average about 7.4 s and 6.7 s. The run does not isolate the cause. The two pipelines use different client code to call Ollama (the course's provider against `ChatOllama`), and LangChain always ran second with the same system prompt. Do not read this as "the framework is faster".
- **Lines of code: 30 against 31.** The framework saved nothing here, because the hand-built pipeline reuses `DenseIndex` from `common/` (written in Module 05). The splitter replaced `chunk_text()`, and the adapter and `format_docs()` added about as many lines back. The framework's savings show up when you need integrations you have not written: a PDF loader, a database-backed vector store, a different model provider.

```mermaid
sequenceDiagram
    participant M as main.py
    participant H as hand-built
    participant C as LangChain chain
    participant O as Ollama
    M->>H: answer(question)
    H->>O: chat(system + sources + question)
    O-->>H: answer
    M->>C: chain.invoke(question)
    C->>O: ChatOllama (same prompt text, different chunks)
    O-->>C: answer
    M->>C: retriever.invoke(question), outside the timer
    C-->>M: documents, for recall@4
```

*What to notice:* the chain returns only a string, so the lesson calls the retriever a second time
to score retrieval. The framework's tidy output hid the documents.

### Why frameworks are designed this way

- **One interface for everything (`Runnable`)** means any step can be swapped, batched, streamed, or run asynchronously without changing its neighbours. The cost is that every step's input and output types are implicit until run time.
- **Metadata on documents** travels through splitting and retrieval, so citations (06.06) still know their source file.
- **Separate query and document embedding methods** support asymmetric models.
- **Retrievers as runnables** make hybrid search, re-ranking, and multi-query (06.05) drop-in replacements.

### Variants and related ideas

- **Other RAG frameworks** (LlamaIndex, Haystack, and others) offer the same pieces with different names and emphasis. The mapping table above transfers.
- **Graph-based orchestration** (LangGraph, Module 08) adds state, loops, and branching on top of the same Runnable interface. That is where frameworks save the most code, because loops with state are tedious to write by hand.
- **Thin internal libraries**: many teams write their own 200-line equivalent of this lesson's chain, with their own interfaces, and use a framework only for loaders and integrations.

### Failure modes, version churn, and lock-in

- **Hidden defaults.** `as_retriever()` means similarity search with `k=4` unless you pass `search_kwargs`. Chunk sizes are in characters, not tokens. `StrOutputParser` drops token usage and the retrieved documents. Each default is reasonable, and each is a decision you did not make.
- **Deep stack traces.** An error in `format_docs()` surfaces several layers inside the Runnable machinery, far from your code.
- **Version churn.** The LangChain project has split into several packages (`langchain-core`, `langchain-text-splitters`, per-provider packages such as `langchain-ollama`) and has deprecated and replaced interfaces between major versions. Tutorials written for older versions often fail on current ones. Pin versions in the lockfile (the course's `uv.lock` does) and upgrade deliberately, with your evaluation suite (06.07) as the regression test.
- **Lock-in.** When framework types (`Document`, `Runnable`) spread through your whole codebase, replacing the framework means rewriting it. Keep framework objects at the edges: adapt them to your own types at the boundary, as `EmbeddingsAdapter` does in the other direction.
- **Evaluation inside the framework.** If your measurement code depends on the framework, you cannot use it to compare against something else. Keep the evaluation independent, as this lesson does.

**When to use a framework:** you need several integrations (loaders, stores, providers) you would
otherwise write yourself; you are prototyping and the defaults are fine; you plan to use graph
orchestration for agents. **When not to:** the request path is small and performance- or
cost-critical; you need full control of prompts, retries, and logging; your team cannot keep up
with the framework's release pace; or the framework would be the only reason for a large
dependency tree.

### Check your understanding

1. In the chain `{"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt`, what does `prompt` receive when you call `chain.invoke("Do gift cards expire?")`?

<details><summary>Answer</summary>

A dict with two keys: `"context"`, the string of numbered sources produced by `format_docs()` from the retrieved documents, and `"question"`, the unchanged string "Do gift cards expire?". The dict of runnables became a `RunnableParallel` that gave the same input to both branches.

</details>

2. Why does LangChain's `Embeddings` interface have two methods when the course's provider has one?

<details><summary>Answer</summary>

Some embedding models are asymmetric: they embed a query and a document differently (for example with different prefixes). Separate `embed_query()` and `embed_documents()` methods let an implementation treat them differently. The adapter maps both onto `embed()`, because `all-MiniLM-L6-v2` is symmetric.

</details>

3. Split `Tents dry fast.` + blank line + `Poles are aluminium.` with `RecursiveCharacterTextSplitter(chunk_size=30, chunk_overlap=0)`. How many chunks?

<details><summary>Answer</summary>

Pieces: `Tents dry fast.` (15 characters) and `\n\nPoles are aluminium.` (2 + 20 = 22). 15 + 22 = 37 > 30, so the first chunk is `Tents dry fast.` and the second is `Poles are aluminium.` after stripping. Two chunks.

</details>

4. The run shows LangChain 1.5 s faster per question. Give two reasons not to conclude that the framework is faster.

<details><summary>Answer</summary>

The two pipelines call Ollama through different client code with possibly different settings, and LangChain always ran second with the same system prompt, so the order is confounded with the pipeline. One outlier (q38 at 13.1 s) also moves the hand-built mean a lot. On 10 questions, none of that is separated.

</details>

5. Your team wants to use LangChain in a new service. Name two things you would do to limit lock-in.

<details><summary>Answer</summary>

Keep framework types at the edges, converting `Document` and messages to your own types at the boundary, and keep the evaluation suite independent of the framework so you can compare a replacement. Also pin versions and upgrade deliberately with the evaluation as the regression test.

</details>

## Code Walkthrough

- **Constants:** `CHUNK_SIZE = 700` and `CHUNK_OVERLAP = 100` characters for both pipelines, `TOP_K = 4`, and one `SYSTEM_PROMPT` and `USER_TEMPLATE` shared by both, so wording cannot explain differences.
- **`# --- hand-built pipeline ---` block:** `chunk_text()` (fixed windows cut at a space) and `HandBuiltRAG`, which builds a `DenseIndex` over the chunks and makes one chat call per question.
- **`# --- langchain pipeline ---` block:** `EmbeddingsAdapter`, `format_docs()`, and `build_langchain_rag()`, which splits, stores, builds the retriever and the prompt template, and composes the LCEL chain.
- **`to_common_messages()` and `provider_as_runnable()`:** convert LangChain message types (`system`, `human`, `ai`) to the course's roles and wrap any `LLMProvider` as a `RunnableLambda`.
- **`langchain_llm()`:** uses `ChatOllama` when the course is configured for Ollama and no provider was injected; otherwise wraps the injected provider (tests use `FakeLLM`).
- **`PromptTap`:** prints the first prompt value with `to_string()` and returns it unchanged.
- **`count_pipeline_lines()`:** counts non-blank, non-comment lines between the marker comments, which is how the "lines of pipeline code" row is computed.
- **`main()` step 4:** times both pipelines per question, and calls the retriever again outside the timer to get the documents for recall@4.

## Run It

```bash
uv sync --group rag
uv run python modules/06-rag/08-rag-with-a-framework/main.py
```

Output captured in CI with Ollama `qwen2.5:1.5b` (the course default is `qwen2.5:3b`) and
`all-MiniLM-L6-v2` on a 4-core CPU. The whole script took 161 s. Trimmed; dropped lines are
marked `...`:

```text
[Step 1] Load the documents and the questions
------------------------------------------------------------------------
  documents                    30
  questions                    10 ({'lookup': 2, 'table': 2, 'multi_doc': 2, 'conflict': 2, 'unanswerable': 2})
  embedder                     sentence-transformers/all-MiniLM-L6-v2

[Step 2] Hand-built pipeline (chunks of 700 chars, 100 overlap)
------------------------------------------------------------------------
  chunks                       201
  index build                  6.1 s
  model                        ollama / qwen2.5:1.5b

[Step 3] LangChain pipeline (same chunk size, overlap, k, and prompt text)
------------------------------------------------------------------------
  chunks                       216
  index build                  5.6 s
  model                        ChatOllama (qwen2.5:1.5b)
  retriever                    VectorStoreRetriever, search_type='similarity'
  retriever search_kwargs      {'k': 4}
  chain steps                  RunnableParallel | ChatPromptTemplate | RunnableLambda | ChatOllama | StrOutputParser

[Step 4] Run the same questions through both pipelines
------------------------------------------------------------------------
  The tap prints the first LangChain prompt in full; compare it with USER_TEMPLATE.
  ---- exact prompt sent to the model (from the tap) ----
  | System: You are a support assistant for Harbor & Pine Outfitters, an outdoor gear retailer. Answer only from the numbered sources in the user's message, not from your own knowledge. Cite the source of every fact with its number in square brackets, like [2]. Answer in 1 to 3 sentences. If the sources don't contain the answer, say 'I don't know based on the documents.'
  | Human: Sources:
  | [1] (care-guide-down-jacket.md) ## Drying
  | 
  | Tumble dry on the lowest heat setting with two or three clean tennis balls or dryer balls to break up clumps of down. ...
  | 
  ...
  | ## Water resistance
  | 
  | [2] (faq.html) ### Do you ship outside the United States?
  | 
  ...
  | ### How long do I have to return something?
  | 
  | Unused items in their original condition can be returned within 60 days of delivery for a full refund. Used gear can be returned once a year within 30 days under our Trail Tested promise, for store credit.
  | 
  ...
  | ### My zipper broke. Is that covered?
  | 
  | [3] (holiday-returns-2026.md) - A customer buys a Basecamp Down Jacket online on November 3, 2026, and it is delivered on November 6. ...
  ...
  | [4] (shipping-policy-domestic.md) ## Late, lost, and damaged packages
  ...
  | Question: I bought a jacket online and never wore it, tags still on. How long do I have to send it back?
  ---- end of prompt ----
  q01 lookup       hand  7.5s   langchain  6.8s
  q02 lookup       hand  7.2s   langchain  7.2s
  ...
  q37 unanswerable hand  6.4s   langchain  5.8s
  q38 unanswerable hand 13.1s   langchain  4.2s

[Step 5] Compare
------------------------------------------------------------------------
  metric                     hand-built  LangChain
  -------------------------  ----------  ---------
  recall@4 (doc hit, n=8)    100%        88%
  refusal accuracy (n=2)     1/2         2/2
  token F1 vs reference      0.44        0.40
  mean latency per question  7.95 s      6.46 s
  chunks                     201         216
  lines of pipeline code     30          31
  Lines are counted in this file between the marker comments (no blanks, no comments).
  Retrieval differs only because the two splitters cut the text in different places.

  q01: I bought a jacket online and never wore it, tags still on. How long do I have to send it back?
    hand-built: Unused items in their original condition can be returned within 60 days of delivery for...
    LangChain:  You have 60 days to return the jacket in its original condition for a full refund.
  q02: If I use the return label you provide, do I have to pay anything for it?
    hand-built: Yes, if you use the return label provided by Harbor & Pine, you will be charged a $7.50...
    LangChain:  Yes, a return shipping fee of $7.50 is deducted from the refund when a customer uses ou...
  ...

[Step 6] What the framework did for you, and what it hid
------------------------------------------------------------------------
  Did for you:
    - Splitting: RecursiveCharacterTextSplitter tries paragraph, line, word, then
      character breaks, and keeps the source metadata on every chunk.
    - Storage and search: InMemoryVectorStore embedded, stored, and ranked by cosine.
    - Prompt filling, message roles, parallel branches, and output parsing in one chain.
    - A uniform interface: swap the store, the model, or the retriever without rewiring.
  Hid from you:
    - The final prompt text. Nothing prints it unless you add a tap (shown above).
    - Retriever defaults: as_retriever() means similarity search with k=4 unless you
      pass search_kwargs. Here k matches by design; change TOP_K and check both.
    - Chunk size is in characters (length_function=len), not tokens.
    - StrOutputParser keeps only the text: token usage and the retrieved documents are
      gone unless you return them from the chain explicitly.
    - Errors surface from deep inside the Runnable stack, several layers from your code.
  Rule of thumb: build it by hand once to know what each step does, then let a
  framework save you the wiring, and keep your evaluation (06.07) independent of it.
```

How to read it: the two pipelines gave similar answers (q01 and q02 above say the same thing in
different words), with small differences in retrieval and refusals that come from the chunking
and that 10 questions cannot separate from noise. The code size was the same. The tap is the most
useful line of the run: it shows that the context for q01 included a drying section and a heading
cut off from its answer.

## Experiment

1. Change `TOP_K` to 6. Both pipelines follow it here; then remove `search_kwargs` from `as_retriever()` and confirm the LangChain retriever silently goes back to its default of 4.
2. Give the splitter Markdown-aware separators, for example `separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""]`. Do the dangling headings in the tap output disappear? Does recall@4 change?
3. Swap the order in step 4 so the LangChain chain runs before the hand-built pipeline for each question. Does the latency gap change sign or shrink?
4. Return the retrieved documents from the chain as well as the answer (hint: `RunnableParallel` with an `"answer"` and a `"docs"` branch), and remove the second `retriever.invoke()` call.
5. Run the LangChain chain with `provider_as_runnable(get_provider())` instead of `ChatOllama`. Is the latency now closer to the hand-built pipeline?

## Exercises

Open `exercises.py`.

1. **Easy:** `format_docs(docs)`: number LangChain documents for the prompt with their source metadata.
2. **Medium:** `EmbeddingsAdapter`: implement LangChain's `Embeddings` interface on top of a course `EmbeddingProvider`, with one `embed()` call per batch.
3. **Hard:** `build_chain(retriever, llm_runnable)`: compose the LCEL chain from a prompt template, a parallel branch, the model, and `StrOutputParser`.

```bash
uv run pytest modules/06-rag/08-rag-with-a-framework --target=exercises
```

## Common Pitfalls

- **Trusting defaults you never read.** `k=4`, character-based chunk sizes, and a parser that drops metadata are all silent choices. Print them, as step 3 does.
- **Never looking at the final prompt.** Add a tap or tracing before you debug any answer.
- **Copying tutorials written for another version.** Check the installed versions in `uv.lock` before copying an import path.
- **Letting framework types spread everywhere.** Adapt at the boundaries so you can replace the framework later.
- **Comparing pipelines that differ in more than one way.** Here the splitter differs, so retrieval differs. Change one thing at a time when you want to attribute a result.
- **Measuring with the framework you are evaluating.** Keep the evaluation code (06.07) independent.

## Industry Reality Check

- **Established:** using framework loaders, splitters, and vector-store integrations to save integration work; standard interfaces for swapping models and stores; pinning framework versions.
- **Emerging:** graph-based orchestration on top of the same interfaces for agents (Module 08); built-in tracing that shows every prompt and tool call.
- **Likely hype:** "a framework makes RAG better". In this run the framework produced the same kind of answers with 31 lines of pipeline code against 30, and every difference in quality traced back to where the text was split.

## Key Takeaways

- A framework standardizes the interfaces between RAG steps (Document, splitter, Embeddings, vector store, retriever, prompt template, Runnable); it does not change what the steps do.
- LCEL composes runnables with `|`; a dict becomes parallel branches and a function becomes a `RunnableLambda`.
- Adapters connect your interfaces to the framework's in both directions, so the same models serve both pipelines.
- The recursive splitter prefers paragraph breaks and makes overlap from whole pieces; it gave 216 chunks against 201 and the only retrieval difference in the run.
- Here the framework saved no code (31 vs 30 lines); inspect its prompt, pin its version, and keep your evaluation independent of it.

## Go Deeper

- 🛠 **LangChain documentation: Introduction**, LangChain (Beginner). The official overview of the components and the Runnable interface used in this lesson, matching the installed major version. [python.langchain.com](https://python.langchain.com/docs/introduction/)
- 📄 **Building Effective Agents**, Anthropic (Intermediate). Argues for starting with simple, direct code and adding framework layers only when they clearly help, a useful counterweight before Module 08. [anthropic.com](https://www.anthropic.com/engineering/building-effective-agents)

## Next

07.01 — How Function Calling Works (Module 07, coming next)
