"""03.06: Running a small open model locally with Hugging Face transformers.

Downloads SmolLM2-135M-Instruct (about 270 MB, CPU-friendly), inspects the next-token
probabilities for a support-desk prompt, generates text with a hand-written greedy loop and
checks it against model.generate(), applies the model's chat template, and measures speed.

Run it with:
    uv run python modules/03-language-models/06-running-a-local-model/main.py
First run needs internet once; the model is cached in ~/.cache/huggingface afterwards.
"""

import time

from common import SetupError, exit_missing, run_main
from common.utils import banner, show, step, table

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:
    exit_missing(exc, "nlp")

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


def load(model_id: str = MODEL_ID) -> tuple[object, object]:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    except OSError as err:
        raise SetupError(
            f"Could not download or load {model_id} ({type(err).__name__}).",
            "Connect to the internet once so the model can be cached, then rerun.",
        ) from err
    model.eval()
    return tokenizer, model


@torch.no_grad()
def next_token_table(
    model: object, tokenizer: object, text: str, k: int = 5
) -> list[tuple[str, float]]:
    ids = tokenizer(text, return_tensors="pt").input_ids  # type: ignore[operator]
    logits = model(ids).logits[0, -1]  # type: ignore[operator]  # scores for the token after the prompt
    probs = logits.softmax(-1)
    top = torch.topk(probs, k)
    return [
        (tokenizer.decode([int(i)]), float(p)) for p, i in zip(top.values, top.indices, strict=True)
    ]  # type: ignore[attr-defined]


@torch.no_grad()
def greedy_generate(
    model: object, ids: torch.Tensor, new_tokens: int, eos_id: int | None = None
) -> torch.Tensor:
    """What model.generate(do_sample=False) does, written out: predict, take the argmax, append, repeat.
    (The library version also caches keys and values so it doesn't recompute the whole prefix.)"""
    for _ in range(new_tokens):
        next_id = model(ids).logits[0, -1].argmax()  # type: ignore[operator]
        ids = torch.cat([ids, next_id.view(1, 1)], dim=1)
        if eos_id is not None and int(next_id) == eos_id:
            break
    return ids


def main() -> None:
    banner("03.06 Running a small open model locally")
    torch.manual_seed(0)

    step(1, "Download (once) and load the model")
    start = time.perf_counter()
    tokenizer, model = load()
    show("model", MODEL_ID)
    show("parameters", f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} M")  # type: ignore[attr-defined]
    show("vocabulary size", len(tokenizer))  # type: ignore[arg-type]
    show("load time", f"{time.perf_counter() - start:.1f} s")

    step(2, "The model's only job: a probability for every possible next token")
    prompt = "Thank you for contacting Harbor and Pine. Your refund"
    table(
        ["next token", "probability"],
        [[repr(t), f"{p:.3f}"] for t, p in next_token_table(model, tokenizer, prompt)],
    )

    step(3, "Generation is that step in a loop")
    ids = tokenizer(prompt, return_tensors="pt").input_ids  # type: ignore[operator]
    mine = greedy_generate(model, ids, 20)
    library = model.generate(ids, max_new_tokens=20, do_sample=False)  # type: ignore[attr-defined]
    show("our greedy loop", repr(tokenizer.decode(mine[0, ids.shape[1] :])))  # type: ignore[attr-defined]
    show("same as model.generate?", torch.equal(mine, library[:, : mine.shape[1]]))

    step(4, "Chat models expect a chat template")
    messages = [
        {"role": "system", "content": "You are a concise support agent for an outdoor gear store."},
        {"role": "user", "content": "My tent pole snapped on the first night. What should I do?"},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)  # type: ignore[attr-defined]
    print("  Template output:")
    for line in str(text).splitlines():
        print("    " + line)
    chat_ids = tokenizer(text, return_tensors="pt").input_ids  # type: ignore[operator]
    start = time.perf_counter()
    out = model.generate(
        chat_ids, max_new_tokens=60, do_sample=False, pad_token_id=tokenizer.eos_token_id
    )  # type: ignore[attr-defined]
    seconds = time.perf_counter() - start
    answer = tokenizer.decode(out[0, chat_ids.shape[1] :], skip_special_tokens=True)  # type: ignore[attr-defined]
    show("reply", answer.strip().replace("\n", " ")[:300])
    new = out.shape[1] - chat_ids.shape[1]
    show("speed", f"{new} tokens in {seconds:.1f} s = {new / seconds:.1f} tokens/s on CPU")


if __name__ == "__main__":
    run_main(main)
