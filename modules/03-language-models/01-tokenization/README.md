# 03.01 — Text as Numbers: Tokenization
> Prerequisites: [02.06](../../02-ai-foundations/06-overfitting-and-evaluation/README.md) | Time: 1 h | Requires: local (one small download for production tokenizers)
> Library versions: tiktoken 0.14.0, tokenizers 0.23.3

## Learning Objectives

You will be able to:

1. Explain why models read **tokens**, not characters or words, and what a vocabulary is.
2. Implement byte-level Byte Pair Encoding (BPE) training, encoding, and decoding from scratch.
3. Count tokens with production tokenizers (tiktoken, Hugging Face), and explain why counts differ by tokenizer and language.
4. Estimate API cost and context-window usage from token counts.

## Connecting to What You Know

Tokenization is a compression dictionary shared by encoder and decoder. Text is UTF-8 bytes;
BPE learns a table of frequent byte sequences and gives each an integer ID, like a dictionary
coder that learns "the " is common enough to deserve one code. The model only ever sees those
integer IDs. Every limit and every bill in LLM APIs is counted in these IDs.

## The Big Idea (Plain English)

Imagine a telegraph operator who charges per symbol sent. On day one they only have the
alphabet, so every message is spelled out letter by letter and is expensive. After a week they
notice that "t" followed by "h" appears constantly, so they add a new symbol to their codebook
that means "th". Now "the" costs two symbols instead of three. They keep going: the most common
pair of symbols in last week's messages gets its own code, then the next most common, and so
on. After a few hundred rounds, whole frequent words ("tent", " the") have a single code.

The operator at the receiving end holds the same codebook, so they can expand every code back
into letters and recover the exact message. A rare name like "Reißverschluss" still goes out
nearly letter by letter, because no shortcut was ever worth learning for it. Nothing is ever
impossible to send; unusual text just costs more symbols.

**Byte Pair Encoding (BPE)** is this process, run by a program on a large pile of text. Each
code in the final codebook is a **token**, the codebook is the **vocabulary**, and the
model only ever sees the code numbers. Common English words become one token, while rare
words, other languages, and numbers take several.

Where the analogy breaks down: the operator would pick shortcuts that make sense to a person,
but BPE only counts. It happily creates tokens like `'s can b'` that cut across words (you
will see exactly that in step 2). The codebook is also frozen after training, while a real
operator would keep adapting. And the receiving model never sees the letters inside a code:
to it, `' tent'` is just the number for one token, which is why models struggle to spell or
count letters.

## Where You've Seen This

Every LLM API prices requests per token (often per million input and output tokens) and caps
each request at a context window (128,000 tokens and up for current models). Teams estimate
the cost of a feature (summarize every ticket, embed every document) by counting tokens first,
as step 5 does. Non-English users often pay more for the same message, because their text
splits into more tokens.

## How It Actually Works

### The problem: a model needs integers from a fixed list

A neural network (Module 02) does arithmetic on numbers. It cannot read the string
`"My tent leaked"` directly. Two parts of a language model force a further constraint. The
input layer looks up one learned vector per input symbol, and the output layer produces one
score per possible next symbol. Both need a **finite, fixed list** of symbols decided before
training starts. So we need a function `encode(text) -> list[int]` and its inverse
`decode(list[int]) -> text` with three properties:

1. **Lossless:** `decode(encode(t)) == t` for any text, including emoji, typos, and order IDs.
2. **Finite vocabulary:** every integer comes from a list of known size (tens of thousands).
3. **Short output:** fewer integers per text means less compute and more text per request.

The obvious choices each fail one of these. Suppose we use **word-level** tokens: split on
spaces and give each distinct word an ID. A vocabulary built from this course's English field
guide has no entry for `Reißverschluss`, `HP-207604`, or the typo `zipepr`. They all become a
single `<unk>` ("unknown") token, and the model has lost the information completely. Property 1
fails. Suppose instead we use **character-level** tokens. Nothing is unknown, but the English
ticket in step 4 becomes 67 tokens instead of 17, nearly four times longer. Property 3 fails, and
in 03.04 you will see that attention's cost grows with the square of the length.

**Subword tokenization** sits between the two: frequent words are one token, and rare strings
break into smaller known pieces. BPE is the most widely used way to build such a vocabulary.

### Intuition, built step by step

**Step 1: text is already a list of small integers.** Python's `str` holds Unicode characters.
`text.encode("utf-8")` turns them into **bytes**, integers from 0 to 255. **UTF-8** is the
standard encoding that writes each character as 1 to 4 bytes. ASCII letters take one byte, so
`"café"` becomes `[99, 97, 102, 195, 169]`: one byte each for `c`, `a`, `f`, and two bytes
(195, 169) for `é`. `ß` is `[195, 159]`, the euro sign `€` is three bytes, and an emoji such as
😀 is four (`[240, 159, 152, 128]`).

**Step 2: bytes make a perfect starting vocabulary.** There are exactly 256 possible byte
values, and every possible text is some sequence of them. If the vocabulary starts with these
256 entries, no input is ever unknown. That is what **byte-level** BPE means. The cost is
length: one token per byte.

**Step 3: merge what is frequent.** Count every pair of neighboring tokens across the training
text. The most frequent pair (say `e` followed by a space) gets a new ID, 256, and every
occurrence is replaced by that one ID. The text gets shorter. Repeat: count again, merge the new
most frequent pair into ID 257, and so on. Each merge is a small compression step, the same
idea a dictionary-based compressor uses.

**Step 4: write the merges down.** The ordered list of merges is the trained tokenizer. To
encode new text later, start from its bytes and replay the merges in the order they were
learned. Training and encoding then cut text the same way, the way an encoder and decoder
must share a schema.

### Precise definition

Notation used below:

- `ids`: the current list of token IDs for the training text. It starts as the UTF-8 bytes.
- `(a, b)`: a **pair**, two IDs that sit next to each other in `ids`.
- `count(a, b)`: how many times the pair occurs in `ids` (overlapping occurrences counted).
- `N`: the number of merges, a setting you choose. The vocabulary size is `|V| = 256 + N`.
- `merges`: an ordered mapping `(a, b) -> new_id`.
- `vocab`: a mapping `id -> bytes`. Entries 0–255 are the single bytes.

**Training**, for `k = 0, 1, ..., N − 1`:

1. Count every adjacent pair in `ids`.
2. Pick the pair `(a, b)` with the highest count. On a tie, `Counter.most_common` returns the
   pair that was seen first, so the earliest pair in the text wins.
3. Create `new_id = 256 + k`. Record `merges[(a, b)] = new_id` and
   `vocab[new_id] = vocab[a] + vocab[b]` (the two byte strings joined).
4. Replace every non-overlapping occurrence of `a, b` in `ids`, left to right, with `new_id`.

**Encoding** new text: start from its bytes. Among the pairs present, find the one whose merge
was learned earliest (the lowest `new_id`). Apply it. Repeat until no present pair has a merge.

**Decoding:** concatenate `vocab[id]` for every ID, then decode the bytes as UTF-8.

The vocabulary only grows by one entry per merge, and every entry is the join of two earlier
entries. That is why decoding is always exact: each ID expands to a fixed byte string.

### Worked example by hand: "low lower lowest"

Train on the 16-character text `"low lower lowest"`. In bytes it is:

| character | l | o | w | ␣ | l | o | w | e | r | ␣ | l | o | w | e | s | t |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| byte | 108 | 111 | 119 | 32 | 108 | 111 | 119 | 101 | 114 | 32 | 108 | 111 | 119 | 101 | 115 | 116 |

(␣ marks a space.) Sixteen bytes means 16 tokens and 15 adjacent pairs.

**Merge 1.** Count the pairs:

| pair | `l o` | `o w` | `␣ l` | `w e` | `w ␣` | `e r` | `r ␣` | `e s` | `s t` |
|---|---|---|---|---|---|---|---|---|---|
| count | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | 1 |

`l o` and `o w` tie at 3. `l o` was seen first, so it wins and becomes ID 256 = `"lo"`.
The text is now 13 tokens: `lo w ␣ lo w e r ␣ lo w e s t`.

**Merge 2.** The top pair is now `lo w` (3 times). ID 257 = `"low"`. The text is 10 tokens:
`low ␣ low e r ␣ low e s t`.

**Merge 3.** The counts are `␣ low` 2, `low e` 2, and every other pair 1. The tie goes to
`␣ low`, which appears first. ID 258 = `" low"` (with a leading space). The text is 8 tokens:
`low | ␣low | e | r | ␣low | e | s | t`.

**Merge 4.** `␣low e` occurs twice. ID 259 = `" lowe"`. The text is 6 tokens:
`low | ␣lowe | r | ␣lowe | s | t`.

| after merge | new token | count when merged | tokens in text | vocabulary size |
|---|---|---|---|---|
| (start) | | | 16 | 256 |
| 1 | `"lo"` (256) | 3 | 13 | 257 |
| 2 | `"low"` (257) | 3 | 10 | 258 |
| 3 | `" low"` (258) | 2 | 8 | 259 |
| 4 | `" lowe"` (259) | 2 | 6 | 260 |

Sixteen bytes became six tokens, 2.67 bytes per token. If we ran a fifth merge, every
remaining pair occurs only once, and the winner would be `low` + `␣lowe` = `"low lowe"`, a
token that spans two words and will almost never be useful again. `main.py` would make that
merge anyway; the `train_bpe` exercise stops when no pair occurs at least twice.

**Encoding a new word.** Encode `"slower"`, a word not in the training text. Its bytes are
`s l o w e r` (115, 108, 111, 119, 101, 114). Replay merges in learned order:

1. Merge 1 (`l o` → 256) applies: `s lo w e r`.
2. Merge 2 (`lo w` → 257) applies: `s low e r`.
3. Merge 3 needs `␣ low`. There is no space before `low`, so it does not apply. Merge 4 needs
   `␣low`, which is absent too. No more merges apply.

Result: `[115, 257, 101, 114]`, four tokens: `s`, `low`, `e`, `r`. Decoding joins
`b"s" + b"low" + b"e" + b"r"` back into `"slower"`. Notice that `"lowe"` only exists *with* a
leading space, so the same letters split differently depending on what came before. Encoding
`" lows"` gives two tokens, `" low"` and `"s"`.

### Pre-tokenization: keep merges inside words

Our `ByteBPE` treats the whole corpus as one long byte string, so merges can cross word
boundaries. In step 2 it learned `' a sleeping bag'` and `'s can be '`, phrases that happen to
repeat in a 4 KB file. Production tokenizers first run **pre-tokenization**: a regular
expression splits the text into chunks (a word with its leading space, a run of digits, a run
of punctuation, whitespace), and BPE merges only inside a chunk. The effects show up in
step 4's `o200k_base pieces`: `' tent'` and `' leaked'` carry their leading space, and
`day 3` becomes `' day'`, `' '`, `'3'` because digits are split off from letters. A leading
space is part of the token, so `" tent"` and `"tent"` are different IDs (Experiment 4).

```mermaid
sequenceDiagram
    participant App as Your code
    participant Tok as Tokenizer
    participant LLM as Model
    App->>Tok: "My tent leaked"
    Tok->>Tok: pre-split into chunks, then UTF-8 bytes
    Tok->>Tok: replay merges in learned order
    Tok->>LLM: [ID, ID, ID]
    LLM->>Tok: next-token IDs
    Tok->>App: decode: vocab[id] bytes joined, then UTF-8
```

*What to notice:* the model sits between two lookups it cannot see past. It receives and
returns integers only; text exists solely at the tokenizer's edges.

### On real text: training on the field guide

```mermaid
flowchart LR
    T["text"] --> B["UTF-8 bytes<br/>(IDs 0-255)"]
    B --> C{"most frequent<br/>adjacent pair?"}
    C -->|"e.g. ('e', ' ')"| M["merge into new ID 256, 257, ..."]
    M --> C
    C -->|"after N merges"| V["vocabulary = 256 bytes + N merged tokens"]
```

*What to notice:* starting from bytes means **any** text can be encoded, with no "unknown
word". Rare text just costs more tokens.

**Training:** repeat N times: count adjacent pairs, merge the most frequent into a new ID, and
record the merge. **Encoding** new text: start from bytes and apply learned merges in the order
they were learned. **Decoding:** look up each ID's bytes and join them.

Trained on our 4 KB field guide, the first merges are `'e '`, `' t'`, `' a'`, `' th'`, and
later ones whole phrases (`' a sleeping bag'`). After 300 merges the guide shrinks from 4,035
bytes to 1,518 tokens (2.66 bytes per token). Production tokenizers train on terabytes of text
and learn 50,000–200,000 tokens. They also pre-split text on spaces and punctuation so merges
don't cross word boundaries.

### Why counts differ

| Text | Our BPE | o200k_base (OpenAI) | GPT-2 |
|---|---|---|---|
| English ticket (67 chars) | 29 | 17 | 16 |
| Order IDs and numbers | 43 | 26 | 26 |
| German sentence | 46 | 16 | 26 |
| JSON | 50 | 24 | 25 |

The newer o200k_base vocabulary covers many languages: German takes 16 tokens there but 26
with GPT-2's English-heavy vocabulary. IDs, numbers, and JSON are expensive everywhere, since
`HP-207604` is several tokens. A rough rule for English is 1 token ≈ 4 characters ≈ ¾ of a word.

### Token budgets

Each request's tokens = system prompt + conversation history + retrieved documents + the
answer. All of it must fit in the context window, and all of it is billed. The 500 course
tickets are about 16,000 tokens (32 each): cheap to send once (a fraction of a cent at an
illustrative $0.15 per million), but a RAG prompt that stuffs in 50 documents every time adds
up quickly (04.06, 04.07).

### Why it is designed this way

| scheme | vocabulary size | tokens for the 67-char English ticket | unknown inputs? |
|---|---|---|---|
| characters / bytes | 256 bytes (or ~150,000 Unicode characters) | 67 | never (bytes) |
| whole words | grows with every new word, ID, and typo | 16 (15 words and the period) | yes, `<unk>` |
| byte-level BPE (o200k_base) | about 200,000, fixed | 17 | never |

Byte-level BPE keeps the "never unknown" guarantee of bytes and gets close to the length of
word-level tokens on common text. It also shares pieces between related words: `lower` and
`lowest` both start with `low`, so what the model learns about `low` helps with both. A
word-level vocabulary would treat them as unrelated IDs.

**Vocabulary size** is a trade-off you can measure. More merges mean shorter sequences: with
300 merges, our tokenizer turned 4,035 bytes into 1,518 tokens (2.66 bytes per token).
But every vocabulary entry costs parameters twice, one row in the input embedding table and one
row in the output layer. For a model with 4,096 numbers per vector, a 200,000-entry vocabulary
is 200,000 × 4,096 = 819.2 million parameters per table. Rare tokens also appear in few
training examples, so their vectors are learned poorly. Production vocabularies settle between
about 30,000 and 200,000 entries. GPT-2 used about 50,000; o200k_base, as its name says, about
200,000.

**Special tokens** are vocabulary entries that no merge produces, such as an end-of-text marker
(`<|endoftext|>` in GPT-2) or the markers that separate system, user, and assistant turns in a
chat model. The application inserts them by ID. tiktoken by default raises an error if
ordinary input text contains the string of a special token, so a user cannot type a fake
"end of system prompt" marker. Treat that as a guard, like escaping SQL parameters.

### Variants and related ideas

- **WordPiece** (used by BERT-family models, including the 03.02 embedding model) is similar to BPE but picks merges by how much they improve a likelihood score rather than by raw count. Word-internal pieces are marked with `##`.
- **Unigram** tokenization (often via the SentencePiece library) starts from a large candidate vocabulary and removes the pieces that matter least. It can score several ways of splitting a word.
- **Byte-level models** skip the vocabulary and read raw bytes. They avoid tokenizer quirks but pay with longer sequences. They are still mostly research.
- Each model family ships its own tokenizer files, and the IDs mean nothing outside that family.

### Failure modes and limits

- **Spelling and letter counting.** The model sees `' strawberry'` as one to three IDs, not ten letters. Questions about letters ask it to recall facts about tokens it never saw split apart.
- **Numbers and arithmetic.** Digits are grouped into chunks that may not line up with place value, so `12345` and `12346` can split differently.
- **Uneven cost across languages.** The German sentence took 46 tokens with our English-trained BPE, 26 with GPT-2, and 16 with o200k_base. Users writing in languages under-represented in tokenizer training pay more and fit less into a context window.
- **Undertrained tokens.** A token that was common in tokenizer training data but rare in model training data has a poorly learned vector and can trigger odd output.
- **Partial characters.** A single token can hold part of a multi-byte character. Step 3 shows `ß` decoding to two `�` pieces one token at a time; only the joined bytes decode correctly. Streaming APIs must buffer bytes until a character is complete.

### Check your understanding

1. Why can a byte-level BPE tokenizer encode any string, while a word-level vocabulary cannot?

<details><summary>Answer</summary>

Its vocabulary starts with all 256 byte values, and every string is a sequence of bytes. In the worst case a string falls back to one token per byte. A word-level vocabulary only knows the words it saw during training, so anything new (a typo, an order ID, a foreign word) becomes `<unk>` and its content is lost.

</details>

2. Continue the worked example: with the four merges learned from `"low lower lowest"`, how is `" lowest"` (with a leading space) encoded?

<details><summary>Answer</summary>

Bytes `␣ l o w e s t`. Merge 1 gives `␣ lo w e s t`, merge 2 gives `␣ low e s t`, merge 3 gives `␣low e s t`, merge 4 gives `␣lowe s t`. No merge exists for `␣lowe s` or `s t`, so the result is three tokens: `" lowe"`, `"s"`, `"t"`.

</details>

3. Doubling the number of merges makes sequences shorter. Why not use a vocabulary of ten million tokens?

<details><summary>Answer</summary>

Each vocabulary entry adds a row to the input embedding table and to the output layer, so parameters and the cost of the final softmax grow with vocabulary size. Most of those extra tokens would also be rare, so the model would see each one in only a few training examples and learn poor vectors for them. The gain in sequence length flattens out long before that point (Experiment 1).

</details>

4. A user's message contains the string `<|endoftext|>`. What should a tokenizer do with it, and why?

<details><summary>Answer</summary>

Encode it as ordinary text (several normal tokens) or reject it, but never map it to the special token's ID. Special tokens carry control meaning to the model, such as "this document ended" or "a new turn starts". Letting user text produce them is an injection risk, the same way unescaped input is in a SQL query. tiktoken raises an error by default in this case.

</details>

## Code Walkthrough

- `pair_counts` and `merge` are the two primitives. `ByteBPE.train` calls them in a loop and builds `vocab` (ID → bytes) as it goes.
- `ByteBPE.encode` repeatedly applies the earliest-learned available merge, which reproduces training's order.
- Step 3 decodes single tokens with `errors="replace"`, so `ß` (two bytes) shows as two `�` pieces. Each byte is a valid token, but half a character isn't printable text. Joining the bytes back restores it exactly (the `assert`).
- `try_tiktoken()` and `try_hf_tokenizer()` download small vocabulary files on first use. Without network the lesson still runs and says what it skipped.

## Run It

```bash
uv run python modules/03-language-models/01-tokenization/main.py
```

Output (captured in CI; trimmed):

```text
[Step 2] Train byte-level BPE from scratch on the field guide
------------------------------------------------------------------------
  corpus size                  4,035 bytes
  first 8 merges               ['e ', ' t', ' a', ' th', 'd ', '. ', 'ou', 'in']
  later merges                 ['. S', 's can b', 's can be ', 'eal', ' and', ' a sleeping bag', 'ure ', 'val']
  tokens after 300 merges      1,518 (2.66 bytes per token)

[Step 3] Encode new text, and decode it back
------------------------------------------------------------------------
  'Pitch your tent before the trip.' 10 tokens ['P', 'itch', ' your', ' tent ', 'before ', 'th', 'e ', 't', 'rip', '.']
  'Zipper split on my sleeping bag' 14 tokens ['Z', 'i', 'p', 'p', 'er', ' s', 'p', 'li', 't ', 'on']
  'Reißverschluss kaputt'      17 tokens ['R', 'e', 'i', '�', '�', 'ver', 's', 'ch', 'l', 'u']

[Step 4] Production tokenizers
------------------------------------------------------------------------
  text                   chars  our BPE (556)  o200k_base  gpt2
  ---------------------  -----  -------------  ----------  ----
  English ticket         67     29             17          16
  Order IDs and numbers  46     43             26          26
  German                 64     46             16          26
  JSON                   62     50             24          25
  o200k_base pieces            ['My', ' tent', ' leaked', ' through', ' the', ' seams', ' in', ' light', ' rain', ' on', ' day', ' ', '3', ' of', ' my', ' trip', '.']

[Step 5] Tokens are the unit of cost and of context
------------------------------------------------------------------------
  tokens in 500 tickets        16,042 (32 per ticket)
  cost to send them once       $0.0024 at $0.15/1M tokens
  tickets that fit in 128k     3,989 (before instructions and answer)
```

## Experiment

1. Train with 50, 300, and 1,000 merges. Plot bytes per token. Where do the gains flatten?
2. Encode `"   "` (three spaces) and `"strawberry"` with o200k_base. Why do LLMs struggle to count the letters in a word?
3. Count tokens for the same support reply in English and in a language you speak. What is the cost ratio?
4. Find the ID of `" tent"` with tiktoken. Is `"tent"` (no leading space) the same token?

## Exercises

Open `exercises.py`.

1. **Easy:** `most_common_pair(ids)`, with first-seen tie-breaking.
2. **Medium:** `train_bpe(text, num_merges)`.
3. **Hard:** `encode` and `decode` that round-trip any text, including emoji.

```bash
uv run pytest modules/03-language-models/01-tokenization --target=exercises
```

## Common Pitfalls

- **Estimating cost by words or characters.** Count tokens with the provider's tokenizer, and remember output tokens usually cost more than input.
- **Assuming one tokenizer fits all models.** Each model family has its own. Counts from one don't transfer.
- **Cutting text at a byte or token boundary and decoding a partial character.** Truncate on characters or whole tokens.
- **Forgetting that whitespace and formatting are tokens.** Pretty-printed JSON costs more than compact JSON.
- **Ignoring the leading space.** `" tent"` and `"tent"` are different tokens. Code that looks up or biases specific token IDs must use the form that actually occurs in context.
- **Concatenating token lists from separately encoded strings.** Encoding `"low"` and `"er"` separately and joining the IDs gives a different sequence from encoding `"lower"`. Encode the final text once.

## Industry Reality Check

- **Established:** BPE-family subword tokenizers are used by nearly every production LLM. Token-based pricing and limits are standard.
- **Emerging:** larger multilingual vocabularies (o200k is about twice GPT-2's 50k), and research on tokenizer-free models that read raw bytes.
- **Likely hype:** "a token is a word." It's a statistical chunk. Odd model behavior with spelling, arithmetic, and rare names often traces back to tokenization.

## Key Takeaways

- Models read integer token IDs. BPE builds the vocabulary by repeatedly merging the most frequent pair, starting from bytes.
- Byte-level BPE can encode any text. Rare words, numbers, and some languages cost more tokens.
- Token counts differ by tokenizer: German was 16 tokens with o200k_base and 26 with GPT-2.
- Cost and context limits are counted in tokens, so measure with the real tokenizer.
- Every part of a prompt (system text, history, documents) uses the same budget.

## Go Deeper

- 🎥 **Let's build the GPT Tokenizer**, Andrej Karpathy (Intermediate). Builds byte-level BPE from scratch in two hours; this lesson's main inspiration. [youtube.com](https://www.youtube.com/watch?v=zduSFxRajkE)
- 📄 **Neural Machine Translation of Rare Words with Subword Units**, Sennrich, Haddow, Birch, 2016 (Advanced). The paper that brought BPE to neural language models. [arxiv.org](https://arxiv.org/abs/1508.07909)
- 🛠 **tiktoken**, OpenAI on GitHub (Beginner). The fast BPE tokenizer used by OpenAI models, with usage examples. [github.com](https://github.com/openai/tiktoken)
- 🛠 **Hugging Face LLM Course: Tokenizers**, Hugging Face (Intermediate). BPE, WordPiece, and Unigram compared. [huggingface.co](https://huggingface.co/learn/llm-course/chapter6/1)

## Next

[03.02 — Embeddings and Cosine Similarity](../02-embeddings/README.md)
