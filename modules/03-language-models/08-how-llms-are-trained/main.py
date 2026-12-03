"""03.08: How modern LLMs are trained: pretraining, instruction tuning, RLHF/DPO, reasoning models.

No GPUs required: each training stage is reduced to the one formula that defines it, computed on
small, concrete numbers. Pretraining loss, the supervised fine-tuning loss mask, a reward
model's pairwise loss, the DPO loss, and a simulation of why "thinking longer" (sampling several
reasoning paths and voting) raises accuracy.

Run it with:
    uv run python modules/03-language-models/08-how-llms-are-trained/main.py
"""

import json
import math
from math import comb

from common import run_main
from common.utils import banner, show, step, table


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def majority_vote_accuracy(p_single: float, n: int) -> float:
    """P(the majority of n independent attempts is right), each right with p_single (n odd)."""
    return sum(
        comb(n, k) * p_single**k * (1 - p_single) ** (n - k) for k in range(n // 2 + 1, n + 1)
    )


def main() -> None:
    banner("03.08 How modern LLMs are trained")

    step(1, "Stage 1, pretraining: predict the next token on trillions of tokens")
    # The model's probability for each actual next token in: "Unused items can be returned within sixty days"
    p_true = {
        "items": 0.08,
        "can": 0.41,
        "be": 0.93,
        "returned": 0.36,
        "within": 0.62,
        "sixty": 0.05,
        "days": 0.97,
    }
    table(
        ["next token", "P(token)", "loss = -ln P"],
        [[t, f"{p:.2f}", f"{-math.log(p):.2f}"] for t, p in p_true.items()],
    )
    loss = -sum(math.log(p) for p in p_true.values()) / len(p_true)
    show("mean loss (cross-entropy)", f"{loss:.3f}  ->  perplexity {math.exp(loss):.1f}")
    print("  Surprising tokens ('sixty') cost the most. Lowering this loss over the whole internet")
    print("  forces the model to absorb grammar, facts, and reasoning patterns.")

    step(2, "Stage 2, supervised fine-tuning (SFT): learn to follow instructions")
    example = {
        "messages": [
            {"role": "user", "content": "Can I return a used tent?"},
            {
                "role": "assistant",
                "content": "Used items are covered by our warranty if they failed because of a defect.",
            },
        ]
    }
    print("  " + json.dumps(example)[:110] + "...")
    tokens = [
        "<user>",
        "Can",
        "I",
        "return",
        "a",
        "used",
        "tent",
        "?",
        "<assistant>",
        "Used",
        "items",
        "are",
        "covered",
        "...",
    ]
    mask = [0] * 9 + [1] * 5
    table(["token", *tokens[6:]], [["counts in loss", *mask[6:]]])
    print(
        "  Same next-token loss, on curated conversations, counted only on the assistant's tokens."
    )

    step(3, "Stage 3a, reward model (RLHF): learn which of two answers people prefer")
    rows = []
    for chosen, rejected in [(2.0, -1.0), (0.5, 0.3), (-0.4, 0.8)]:
        rows.append(
            [
                chosen,
                rejected,
                f"{sigmoid(chosen - rejected):.2f}",
                f"{-math.log(sigmoid(chosen - rejected)):.3f}",
            ]
        )
    table(["r(chosen)", "r(rejected)", "P(chosen preferred)", "loss"], rows)
    print(
        "  Loss = -ln sigmoid(r_chosen - r_rejected). RL (e.g. PPO) then tunes the LLM to score high."
    )

    step(4, "Stage 3b, DPO: skip the reward model, learn from preferences directly")
    beta = 0.1
    # log-probabilities of each full answer under the model being trained and a frozen reference copy
    cases = {
        "before training": (-42.0, -40.0, -42.0, -40.0),
        "after some steps": (-38.0, -46.0, -42.0, -40.0),
    }
    rows = []
    for name, (pc, pr, rc, rr) in cases.items():
        margin = beta * ((pc - rc) - (pr - rr))
        rows.append(
            [
                name,
                f"{pc - rc:+.0f}",
                f"{pr - rr:+.0f}",
                f"{margin:+.2f}",
                f"{-math.log(sigmoid(margin)):.3f}",
            ]
        )
    table(["", "chosen vs ref", "rejected vs ref", "margin", "DPO loss"], rows)
    print("  The loss falls as the model raises the chosen answer and lowers the rejected one,")
    print("  relative to where it started; beta limits how far it drifts from the reference.")

    step(5, "Reasoning models: spend more compute at answer time")
    p = 0.6
    table(
        ["reasoning paths sampled", "accuracy with majority vote"],
        [[n, f"{majority_vote_accuracy(p, n):.3f}"] for n in (1, 3, 5, 11, 25)],
    )
    print("  Models trained (often with RL on checkable problems) to reason step by step, and")
    print("  sampled several times, trade latency and tokens for accuracy.")


if __name__ == "__main__":
    run_main(main)
