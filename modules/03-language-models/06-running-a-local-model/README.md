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

## Where You've Seen This

Companies run open-weight models locally or in their own cloud when data can't leave the
network, when per-request API costs add up, or when they need to fine-tune (Module 13). Ollama
(Module 04) packages the same kind of model behind an API, with faster inference code.

## How It Actually Works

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

### Next-token probabilities

After "Thank you for contacting Harbor and Pine. Your refund", the model puts 26% on " is",
14% on " will", and 8% on " and". These are the same softmax probabilities 03.03 computed by
counting, now from a 135-million-parameter network.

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

### Chat templates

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

### Small models are fluent, not reliable

The 135M model's advice ("make sure you've got a sturdy branch or tree to support it") is
grammatical and useless. Quality grows with model size and training. The course's default
Ollama model has 3 billion parameters (22× larger), and cloud models are larger still. Speed on
CPU here was 20 tokens per second.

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
