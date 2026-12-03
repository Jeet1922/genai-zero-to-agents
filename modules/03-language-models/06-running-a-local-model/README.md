# 03.06 — Running a Small Open Model Locally
> Prerequisites: [03.05](../05-transformer-architecture/README.md) | Time: 45 min | Requires: local (one 270 MB download)
> Library versions: transformers 5.25.1, huggingface-hub 2.5.0, torch 2.15.0 (CPU)

## Learning Objectives

You will be able to:

1. Load a pretrained model and tokenizer from the Hugging Face Hub with `transformers`.
2. Inspect a real model's next-token probabilities.
3. Explain what `model.generate()` does by writing the greedy loop yourself.
4. Format conversations with a chat template, and say why instruct models need one.
5. Measure generation speed and explain what limits it.

## Connecting to What You Know

The Hugging Face Hub is a package registry for models: `from_pretrained("org/name")` downloads
a versioned artifact (weights, config, tokenizer files) into a local cache, much like a package
manager. `AutoModelForCausalLM` is a factory that reads the config and builds the right
architecture class. The model you load is 03.05's design scaled up: SmolLM2-135M is a
decoder-only Transformer with 30 layers and a 49,152-token vocabulary.

## The Big Idea (Plain English)

Instead of training a model from nothing (03.05's 40 seconds produced a parrot), you download
one that someone already trained on trillions of words. Then you ask it the same question as
before: "what comes next?", over and over, one token at a time.

Think of hiring a writer who has read a whole library. You do not teach them to write; you
bring them in (download and load), hand them the start of a sentence, and they offer their best
guess for the next word along with how sure they are. You write that word down, read the
sentence back to them, and ask again. To save time, the writer keeps notes on what they already
read (the cache), so each new word only costs them a glance at the latest addition. Some writers
were also trained to work as assistants: they expect a memo in a fixed format with "from the
customer" and "your reply" sections (the chat template). Hand them a memo in the wrong format
and they start writing something else, like an email signature.

The analogy breaks down in two places. The writer has no memory between requests: every call
starts from the same fixed weights, and the only "memory" is the text you pass in. And the
writer never plans ahead. Each word is chosen only from the probabilities for the next
position; there is no outline of the rest of the answer.

## Where You've Seen This

Companies run open-weight models locally or in their own cloud when data can't leave the
network, when per-request API costs add up, or when they need to fine-tune (Module 13). Ollama
(Module 04) packages the same kind of model behind an API, with faster inference code.

## How It Actually Works

### The problem

03.05 built the architecture and trained it for 35.5 s. The result had 106,417 parameters and
could only recite a 4 KB text. Useful models have hundreds of millions to hundreds of billions
of parameters and were trained on trillions of tokens, at a cost far beyond a laptop. So in
practice you do not train; you download someone else's trained weights. That raises practical
questions this lesson answers: what exactly is in the download, how much memory it needs, how
text generation runs on it, why it is slow or fast, and what input format it expects.

### Intuition, built step by step

1. A trained model is an **artifact**: an architecture description plus the numbers (weights)
   that fill it, plus the tokenizer that turns text into ids. That is what the Hub stores.
2. Loading it means building the architecture from the description, then copying the stored
   numbers into it. The memory needed is roughly the number of parameters times the bytes per
   number.
3. One forward pass on the prompt gives logits at every position. Only the last position's
   logits matter for generation; softmax turns them into next-token probabilities.
4. Generation repeats that step: choose a token, append it, run again.
5. Repeating the whole forward pass for every new token wastes work. The **KV cache** stores the
   parts that do not change, so each step only processes the newest token.
6. Even with the cache, each new token requires reading all the weights from memory once. That
   read, not the arithmetic, usually sets the speed.
7. Instruct models were fine-tuned on conversations in one exact format. You must reproduce
   that format, the **chat template**, or the model behaves like a plain text continuer.

### What is inside a model checkpoint

A **checkpoint** is a saved snapshot of a model's weights (plus the files needed to use them).
A typical Hub repository for a model like SmolLM2 contains:

| file (typical names) | contents | software analogy |
|---|---|---|
| `config.json` | architecture hyperparameters: number of layers, width, heads, vocabulary size, context length, model class | a deployment manifest |
| `model.safetensors` | every weight tensor, by name, with its shape and number format | the compiled binary |
| `tokenizer.json`, `tokenizer_config.json` | the subword vocabulary and merge rules (03.01), the special tokens, and the chat template | the serialization schema |
| `generation_config.json` | default generation settings, such as the end-of-sequence token id | default runtime flags |

A **tensor** is an n-dimensional array of numbers (02.05). The weights file is a dictionary
from names to tensors, one entry per layer component, with names like
`model.layers.0.self_attn.q_proj.weight` and shapes like (width, width). These are the same
pieces as 03.05's `qkv`, `proj`, `mlp`, and LayerNorm parameters, just more of them.
**safetensors** is a file format that stores raw arrays plus a small header. Unlike older
pickle-based checkpoint files, loading it cannot run arbitrary code, which matters when you
download files from strangers.

`AutoModelForCausalLM.from_pretrained` reads `config.json`, picks the matching model class
(the factory pattern), allocates its tensors, and fills them from the weights file.

### Loading

```python
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32
)
```

The first call downloads about 270 MB to `~/.cache/huggingface`; later calls load from disk in
a few seconds. `dtype` chooses the number format; float32 is safest on CPU. On a GPU, bfloat16
halves the memory (13.03 covers smaller formats).

**Version note:** transformers v5 uses `dtype=`; older tutorials pass `torch_dtype=`.

The number formats you will meet:

- **float32**: 4 bytes per number, about 7 significant decimal digits. The default for training
  small models and the safest choice on CPU.
- **float16**: 2 bytes, about 3 significant digits, and a small range (it overflows above
  65,504). Fast on GPUs but can overflow inside large models.
- **bfloat16** ("brain float"): 2 bytes, about 2–3 significant digits, but the same range as
  float32. Most large models are trained and shipped in bfloat16 because the range matters more
  than the precision.

### Memory needed: parameters × bytes per parameter

The weights alone need:

memory (bytes) = number of parameters × bytes per parameter

| model size | float32 (4 bytes) | bfloat16 (2 bytes) |
|---|---|---|
| 135 million (this lesson) | 135,000,000 × 4 = 540 MB | 270 MB |
| 3 billion (the course's default Ollama model size) | 12 GB | 6 GB |
| 7 billion | 28 GB | 14 GB |

(Here 1 GB = 10⁹ bytes.) The 270 MB download matches 2 bytes per parameter; loading with
`dtype=torch.float32` doubles that to about 540 MB in RAM. On top of the weights you need
memory for the KV cache (below), for intermediate activations, and for the framework itself, so
plan for roughly 20–50% more. A 7B model does not fit in bfloat16 on a 16 GB laptop next to an
operating system and a browser; that is why 13.03's 4-bit formats (about 0.5 bytes per
parameter, so about 3.5 GB for 7B) matter.

### Next-token probabilities

After "Thank you for contacting Harbor and Pine. Your refund", the model puts 26% on " is",
14% on " will", and 8% on " and". These are the same softmax probabilities 03.03 computed by
counting, now from a 135-million-parameter network.

Two things to read from the table. First, the top five tokens add up to
0.263 + 0.143 + 0.077 + 0.061 + 0.048 = 0.592, so about 41% of the probability is spread over
the other 49,147 tokens. Second, since softmax probabilities are proportional to exp(logit),
the ratio of two probabilities gives the gap between their logits:
ln(0.263 / 0.143) ≈ 0.61. The model scores " is" only about 0.6 higher than " will"; small
changes in the prompt can swap them.

### `generate()` is a loop

```mermaid
flowchart LR
    P[prompt ids] --> F["forward pass: logits for every position"]
    F --> L["take logits at the LAST position"]
    L --> C{"greedy: argmax<br/>sampling: 03.07"}
    C --> A[append token]
    A --> E{"end token or<br/>max_new_tokens?"}
    E -->|no| F
    E -->|yes| D[decode to text]
```

*What to notice:* one forward pass per new token. `model.generate()` adds a **KV cache**: it
saves each layer's keys and values for the prefix, so each step only processes the newest token.
`greedy_generate()` recomputes everything each step and produces identical tokens.

The precise algorithm, for a prompt of ids t₀ … t_{n−1}:

1. Run the model on all ids. Take row n − 1 of the logits (a vector of length V, the vocabulary
   size).
2. Choose the next id: **greedy decoding** takes the argmax (the id with the highest logit);
   sampling draws at random (03.07).
3. Append it. Stop if it is the end-of-sequence id or if `max_new_tokens` new ids were made.
   Otherwise go to step 1 with the longer sequence.
4. Decode only the new ids to text (`out[0, prompt_len:]`).

### Prefill and decode

Generation has two phases with different costs.

- **Prefill** processes the whole prompt in one forward pass. All prompt positions are computed
  in parallel, like 03.05's training pass. It produces the first new token and fills the KV
  cache. Its duration is the **time to first token**.
- **Decode** then produces one token per forward pass, each step processing a single new
  position. Its speed is reported as **tokens per second**.

```mermaid
sequenceDiagram
    participant App
    participant Model
    participant Cache as KV cache
    App->>Model: prefill: all 20 prompt tokens in one pass
    Model->>Cache: store K and V for positions 0-19, every layer
    Model-->>App: new token 1
    loop decode, 9 more times
        App->>Model: only the newest token
        Cache-->>Model: K and V of all earlier positions
        Model->>Cache: append this position's K and V
        Model-->>App: next token
    end
```

*What to notice:* after prefill, each step sends one token in and reads everything else from
the cache.

### The KV cache, with a worked count

In 03.04's attention, each position computes a query, a key, and a value. Because of the causal
mask, a position's key and value never change once computed: later tokens cannot affect earlier
ones (03.05 Step 3 showed a difference of 0.0). So they can be stored and reused. The query of
the newest token is the only new thing each step needs, plus its own key and value.

Count the **token-positions** the model must push through all its layers to generate 10 new
tokens after a 20-token prompt.

| step | without cache (positions processed) | with cache |
|---|---|---|
| new token 1 | 20 | 20 (prefill) |
| new token 2 | 21 | 1 |
| new token 3 | 22 | 1 |
| … | … | … |
| new token 10 | 29 | 1 |
| **total** | 20 + 21 + … + 29 = **245** | 20 + 9 = **29** |

The cache cuts the work from 245 to 29 token-positions, about 8.4 times less, and the gap grows
with longer outputs: without the cache, total work grows with the square of the output length.
Attention itself still has to read all cached keys each step, so the cache removes the
recomputation, not the reading.

The cache costs memory. Per token it stores one key and one value vector in every layer:

KV cache bytes per token = 2 × L × d_kv × bytes per number

where L is the number of layers, d_kv is the total width of the keys (the model width d for
standard attention), and 2 counts keys and values. For a model with L = 32 and d_kv = 4,096 in
bfloat16: 2 × 32 × 4,096 × 2 = 524,288 bytes, or 0.5 MiB per token. A 4,096-token
conversation therefore needs 2 GiB of cache, per conversation. Grouped-query attention (03.05
variants) shrinks d_kv by sharing keys and values between heads.

### Why tokens per second is limited by memory bandwidth

Each decode step multiplies one new vector by every weight matrix in the model. That is about
2 floating-point operations (one multiply, one add) per parameter, and every parameter must be
read from memory once. For this lesson's model in float32:

- Arithmetic: 2 × 135 million ≈ 270 million operations per token. At the measured
  20.0 tokens/s, that is 5.4 billion operations per second, a small fraction of what a modern
  multi-core CPU can do.
- Memory: 540 MB of weights read per token. At 20.0 tokens/s, that is about 10.8 GB per
  second, which is in the range of a laptop's memory bandwidth (roughly tens of GB/s).

The processor spends most of its time waiting for weights to arrive. This gives a quick
estimate: maximum tokens/s ≈ memory bandwidth ÷ model size in bytes. With 50 GB/s and a
7B model in bfloat16 (14 GB), the ceiling is about 50 ÷ 14 ≈ 3.6 tokens/s. Halving the bytes
per parameter (float32 → bfloat16, or bfloat16 → 8-bit) roughly doubles decode speed, which is
the main reason local runtimes use quantized weights. Prefill is different: many prompt
positions share each weight read, so it is limited by arithmetic instead.

### Chat templates and special tokens

Instruct models are fine-tuned (03.08) on conversations wrapped in special tokens. SmolLM2 uses
ChatML:

```text
<|im_start|>system
You are a concise support agent for an outdoor gear store.<|im_end|>
<|im_start|>user
My tent pole snapped on the first night. What should I do?<|im_end|>
<|im_start|>assistant
```

`apply_chat_template` produces this from a list of role/content dicts. Without the template, the
model sees plain text and does plain-text continuation. Step 3's raw prompt continued like an
email signature ("Best regards, [Your Name]"), not like an assistant.

A **special token** is a vocabulary entry reserved for structure, such as `<|im_start|>` and
`<|im_end|>`. The tokenizer maps each to a single id and never splits it, and normal text never
produces it, so the model can rely on it as a delimiter, like a message boundary in a framed
protocol. The final line `<|im_start|>assistant` (added by `add_generation_prompt=True`) is the
cue to start the reply. The model learned to end its turn with `<|im_end|>`, and generation
stops when it emits the end-of-sequence id or reaches `max_new_tokens` (the 60-token reply in
Step 4 hit the limit). The template itself is stored in the tokenizer files, so each model
family can use a different format. Always call `apply_chat_template` instead of writing the
format by hand in production code.

### Base vs. instruct models

A **base model** is the output of pretraining (03.08): it continues documents. An **instruct
model** (also called a chat model) is a base model fine-tuned on conversations in a chat
template. Hub repositories often publish both, for example `HuggingFaceTB/SmolLM2-135M` (base)
and `HuggingFaceTB/SmolLM2-135M-Instruct`. Use instruct models for assistants and agents. Use
base models as a starting point for your own fine-tuning (Module 13) or for pure text
completion.

### Small models are fluent, not reliable

The 135M model's advice ("make sure you've got a sturdy branch or tree to support it") is
grammatical and useless. Quality grows with model size and training. The course's default
Ollama model has 3 billion parameters (22× larger), and cloud models are larger still. Speed on
CPU here was 20 tokens per second.

### Why it is designed this way

- **A registry plus a local cache** separates publishing from running, like a package manager:
  versioned artifacts, downloaded once, reused offline.
- **Config plus weights plus tokenizer** keeps the architecture code generic. One model class
  serves every checkpoint of that family; only the numbers differ.
- **Caching instead of recomputing** trades memory for time. Recomputing is simpler and was
  used in early generation code, but its cost grows with the square of the output length.
- **Templates in the tokenizer config** keep the format next to the model that was trained on
  it, so client code does not need to know each family's format.

### Variants and related ideas

- **Quantization** stores weights in 8 or 4 bits to cut memory and raise decode speed, with a
  small quality loss (13.03). Ollama ships models this way.
- **Inference servers** batch many users' decode steps together, so each weight read serves
  many requests. That raises total throughput, which is how hosted APIs stay affordable
  (Module 14).
- **Speculative decoding** lets a small model draft several tokens and the large model verify
  them in one pass, using the fact that verifying is a prefill-like, parallel step.

### Failure modes and limits

- **Out of memory.** Loading fails or the machine starts swapping when parameters × bytes per
  parameter plus overhead exceeds RAM. Use a smaller model or a smaller number format.
- **Wrong or missing template.** Output quality drops sharply and the model may write both
  sides of the conversation.
- **Context overflow.** The prompt plus new tokens must fit within the model's context length,
  and the KV cache grows with it.
- **Slow first run.** The download happens once; with no network and no cache, `load()` raises
  a `SetupError` that tells you to connect once.
- **Platform differences.** Different hardware and library builds sum numbers in different
  orders, so a near-tie can produce a slightly different reply (03.07).

### Check your understanding

1. How much memory do the weights of a 1.5-billion-parameter model need in float32 and in
   bfloat16?

<details><summary>Answer</summary>

1.5 × 10⁹ × 4 bytes = 6 GB in float32, and 1.5 × 10⁹ × 2 bytes = 3 GB in bfloat16. Add
headroom for the KV cache, activations, and the framework.

</details>

2. Without a KV cache, how many token-positions are processed to generate 5 tokens after a
   10-token prompt? With a cache?

<details><summary>Answer</summary>

Without: 10 + 11 + 12 + 13 + 14 = 60. With: 10 (prefill) + 4 × 1 = 14.

</details>

3. A laptop has 40 GB/s of memory bandwidth. Roughly what is the best-case decode speed for a
   3B model in bfloat16?

<details><summary>Answer</summary>

The weights are 3 × 10⁹ × 2 = 6 GB, read once per token. 40 ÷ 6 ≈ 6.7 tokens/s at best.

</details>

4. Why can the model's keys and values for earlier positions be cached, but not their logits
   for a different future?

<details><summary>Answer</summary>

The causal mask means a position's keys and values depend only on tokens at or before it, so
appending tokens never changes them. Everything about the new position (its query, its
attention output, its logits) depends on the new token, so it must be computed fresh.

</details>

5. You send an instruct model the raw text "What is your returns policy?" without a template.
   What is it likely to do, and why?

<details><summary>Answer</summary>

Continue the text as a document: add more questions, a heading, or a signature, rather than
answer. It was fine-tuned to answer only after the assistant cue in its template, so without
that cue it falls back to plain continuation, as Step 3's "Best regards" output shows.

</details>

## Code Walkthrough

- `load()` wraps `from_pretrained` and converts a download failure (`OSError`) into a `SetupError` with the fix ("connect once").
- `next_token_table()` runs one forward pass, takes `logits[0, -1]` (batch 0, last position), applies softmax, and decodes the top 5 IDs.
- `greedy_generate()` is the loop above. The script checks `torch.equal(mine, library)` against `model.generate(..., do_sample=False)`.
- Offline tests build a tiny randomly initialized GPT-2 (`GPT2Config(n_layer=2, n_embd=32)`) and check the greedy loop against `generate()` on it. The real-model test is marked `integration`.

## Run It

```bash
uv run python modules/03-language-models/06-running-a-local-model/main.py
```

Output (captured in CI on a 4-core CPU; your reply text may differ slightly by platform):

```text
[Step 1] Download (once) and load the model
------------------------------------------------------------------------
  model                        HuggingFaceTB/SmolLM2-135M-Instruct
  parameters                   135 M
  vocabulary size              49152
  load time                    4.3 s

[Step 2] The model's only job: a probability for every possible next token
------------------------------------------------------------------------
  next token  probability
  ----------  -----------
  ' is'       0.263
  ' will'     0.143
  ' and'      0.077
  's'         0.061
  ' of'       0.048

[Step 3] Generation is that step in a loop
------------------------------------------------------------------------
  our greedy loop              ' is appreciated.\n\nBest regards,\n[Your Name]\n[Your Email]\n['
  same as model.generate?      True

[Step 4] Chat models expect a chat template
------------------------------------------------------------------------
  Template output:
    <|im_start|>system
    You are a concise support agent for an outdoor gear store.<|im_end|>
    <|im_start|>user
    My tent pole snapped on the first night. What should I do?<|im_end|>
    <|im_start|>assistant
  reply                        That's a pretty common issue. First, make sure you've got a sturdy tent pole and a sturdy branch or tree to support it. ...
  speed                        60 tokens in 3.0 s = 20.0 tokens/s on CPU
```

## Experiment

1. Swap in `HuggingFaceTB/SmolLM2-360M-Instruct` (about 3× larger). Is the advice better? How does speed change?
2. Generate the chat reply *without* the template (pass the raw user text). Compare.
3. Time `greedy_generate` against `model.generate` for 100 tokens. How much does the KV cache save?
4. Print `model.config`. Find the number of layers, heads, and the hidden size, and compare with 03.05's MiniGPT.

## Exercises

Open `exercises.py`.

1. **Easy:** `chatml(messages)`: produce the template string by hand.
2. **Medium:** `top_k_tokens(probs, k)`.
3. **Hard:** `greedy_decode(next_probs, prompt, max_new)`: a model-agnostic generation loop with stop tokens. Module 08 uses the same loop shape for agents.

```bash
uv run pytest modules/03-language-models/06-running-a-local-model --target=exercises
```

## Common Pitfalls

- **No chat template for an instruct model.** Output quality drops sharply.
- **Decoding the whole sequence.** Slice off the prompt (`out[0, prompt_len:]`) before decoding the reply.
- **Missing `model.eval()` and `torch.no_grad()`.** You waste memory on gradients and may leave dropout on.
- **Sizing memory from the download.** A 270 MB bfloat16 download becomes about 540 MB in RAM when loaded as float32, plus the KV cache and activations.
- **Measuring speed on the first call.** The first call includes one-time setup work. Time a second call, and report prefill (time to first token) and decode (tokens/s) separately.
- **Trusting small models with facts.** They produce confident, plausible text. Ground them with retrieval (Module 06).
- **Unpinned model revisions.** Models on the Hub can be updated. Pin `revision=` in production.

## Industry Reality Check

- **Established:** the Hugging Face Hub and `transformers` as the standard way to get and run open models. Every open model ships a chat template.
- **Emerging:** small models (0.1–3B parameters) good enough for narrow tasks on laptops and phones, especially after fine-tuning (Module 13).
- **Likely hype:** "a laptop model replaces a frontier model." Not for open-ended reasoning, as step 4 shows. For classification, extraction, or routing with good prompts or fine-tuning, often yes. Measure it.

## Key Takeaways

- `from_pretrained` downloads and caches a model and tokenizer, and `AutoModelForCausalLM` picks the architecture from the config.
- A real LLM gives a probability for every token in its vocabulary, exactly like the toy models.
- `generate()` is a loop: forward pass, choose a token, append, repeat. The KV cache only makes it faster.
- Instruct models need their chat template.
- Small models are fluent but unreliable; quality scales with size and training.

## Go Deeper

- 🛠 **Hugging Face LLM Course**, Hugging Face (Beginner). Pipelines, tokenizers, models, and the Hub, hands-on. [huggingface.co](https://huggingface.co/learn/llm-course/chapter1/1)
- 🛠 **Text generation strategies**, transformers documentation (Intermediate). Every `generate()` option, including caching and decoding methods. [huggingface.co](https://huggingface.co/docs/transformers/generation_strategies)
- 🛠 **Chat templates**, transformers documentation (Intermediate). How templates work and why they matter. [huggingface.co](https://huggingface.co/docs/transformers/chat_templating)

## Next

[03.07 — Sampling: Temperature, Top-k, Top-p](../07-sampling/README.md)
