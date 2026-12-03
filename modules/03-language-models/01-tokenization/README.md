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

Imagine a telegraph operator charging per symbol. Over time they invent shorthand for phrases
they send constantly ("ETA", "ASAP") but still spell out rare names letter by letter. BPE
builds that shorthand automatically from a pile of text. Common English words become one
symbol, while rare words, other languages, and numbers take several.

## Where You've Seen This

Every LLM API prices requests per token (often per million input and output tokens) and caps
each request at a context window (128,000 tokens and up for current models). Teams estimate
the cost of a feature (summarize every ticket, embed every document) by counting tokens first,
as step 5 does. Non-English users often pay more for the same message, because their text
splits into more tokens.

## How It Actually Works

### Byte-level BPE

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
