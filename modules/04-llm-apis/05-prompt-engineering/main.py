"""04.05: Prompt engineering, measured: zero-shot, label definitions, few-shot, and chain-of-thought.

Classifies 24 hand-written support messages (phrased differently from the course dataset) with
four prompt variants, and reports accuracy, latency, and output tokens for each. The point is
the method: change one thing, measure on a labeled set, keep what helps.

Run it with:
    uv run python modules/04-llm-apis/05-prompt-engineering/main.py
"""

import re
import time
from string import Template

from common import run_main
from common.llm import LLMProvider, Message, get_provider
from common.utils import banner, show, step, table

LABELS = ["shipping", "returns", "billing", "product_defect", "account", "sizing"]

EVAL_SET = [
    ("The box never showed up and it has been two weeks", "shipping"),
    ("Courier left my parcel at the wrong house", "shipping"),
    ("Can you send my order to my office instead of home?", "shipping"),
    ("Your site says out for delivery since Monday", "shipping"),
    ("You billed me two times for one jacket", "billing"),
    ("Why is there an extra $40 on my statement?", "billing"),
    ("I need a VAT receipt for my purchase", "billing"),
    ("The discount from your newsletter wasn't applied", "billing"),
    ("The stove valve is spewing gas", "product_defect"),
    ("Tent pole cracked on the second night", "product_defect"),
    ("Water got through my rain shell within ten minutes", "product_defect"),
    ("The sole is peeling off my boots after one hike", "product_defect"),
    ("I want my money back, sending the pack back", "returns"),
    ("Can I swap these boots for a larger pair?", "returns"),
    ("Is it too late to send back a gift from Christmas?", "returns"),
    ("I shipped the jacket back last week, any update?", "returns"),
    ("I forgot my login and the reset email never arrives", "account"),
    ("Please erase everything you store about me", "account"),
    ("How do I change the phone number on my profile?", "account"),
    ("My loyalty points disappeared", "account"),
    ("Is the jacket roomy enough to layer a fleece under it?", "sizing"),
    ("Do these run small? I'm a 10.5 usually", "sizing"),
    ("What length poles should I get at 6'2\"?", "sizing"),
    ("Will the women's pack fit someone with a long torso?", "sizing"),
]

DEFINITIONS = """Categories:
- shipping: delivery status, lost or late packages, delivery address changes
- returns: sending items back, exchanges, return windows, return refunds
- billing: charges, payments, invoices, receipts, discounts, prices
- product_defect: broken, leaking, damaged, or unsafe products; warranty claims
- account: login, passwords, profile details, personal data, loyalty points
- sizing: fit, sizes, dimensions, which size to buy"""

FEW_SHOT = [
    ("Tracking hasn't moved in 5 days", "shipping"),
    ("I'd like to return the tent, it's unused", "returns"),
    ("I was charged twice for order HP-207604", "billing"),
    ("The zipper split the first time I used it", "product_defect"),
    ("I can't log in to see my orders", "account"),
    ("How does the down jacket run? I'm between sizes", "sizing"),
]

PROMPTS = {
    "1 zero-shot, bare": Template("What category is this customer message?\n\n$text"),
    "2 + label list and rules": Template(
        f"Classify the customer message into exactly one category.\n{DEFINITIONS}\n\nReply with only the category name.\n\nMessage: $text"
    ),
    "3 + few-shot examples": Template(
        f"Classify the customer message into exactly one category.\n{DEFINITIONS}\n\nExamples:\n"
        + "\n".join(f"Message: {t}\nCategory: {c}" for t, c in FEW_SHOT)
        + "\n\nReply with only the category name.\n\nMessage: $text\nCategory:"
    ),
    "4 + think step by step": Template(
        f"Classify the customer message into exactly one category.\n{DEFINITIONS}\n\n"
        "First write one short sentence of reasoning. Then on the last line write 'Category: <name>'.\n\nMessage: $text"
    ),
}


def parse_label(reply: str) -> str | None:
    """Prefer an explicit 'Category: x' line; otherwise the first label mentioned."""
    text = reply.lower().replace("product defect", "product_defect")
    if match := re.search(r"category:\s*([a-z_]+)", text):
        return match.group(1) if match.group(1) in LABELS else None
    positions = [(text.find(label), label) for label in LABELS if label in text]
    return min(positions)[1] if positions else None


def evaluate(llm: LLMProvider, template: Template) -> dict[str, float]:
    correct = tokens = 0
    start = time.perf_counter()
    for text, label in EVAL_SET:
        reply = llm.chat(
            [Message.user(template.substitute(text=text))], temperature=0, max_tokens=80
        )
        correct += parse_label(reply.content) == label
        tokens += reply.usage.output_tokens if reply.usage else 0
    seconds = time.perf_counter() - start
    return {
        "accuracy": correct / len(EVAL_SET),
        "seconds_per_call": seconds / len(EVAL_SET),
        "output_tokens": tokens / len(EVAL_SET),
    }


def main(provider: LLMProvider | None = None) -> None:
    banner("04.05 Prompt engineering, measured")
    llm = provider or get_provider()
    show("provider / model", f"{llm.name} / {llm.model}")
    show("labeled messages", len(EVAL_SET))

    step(1, "Four prompt variants, each adding one technique")
    print(
        "  "
        + PROMPTS["2 + label list and rules"]
        .substitute(text="<message>")
        .replace("\n", "\n  ")[:420]
    )

    step(2, "Measure every variant on the same labeled set (temperature 0)")
    rows = []
    for name, template in PROMPTS.items():
        r = evaluate(llm, template)
        rows.append(
            [
                name,
                f"{r['accuracy']:.0%}",
                f"{r['seconds_per_call']:.2f}",
                f"{r['output_tokens']:.0f}",
            ]
        )
    table(["prompt", "accuracy", "s / call", "output tokens"], rows)

    step(3, "Read the results")
    print(
        "  - A bare prompt often answers in prose or invents labels: parsing fails, accuracy drops."
    )
    print("  - Definitions and a strict output format usually give the biggest jump.")
    print("  - Few-shot examples help most where categories overlap (returns vs. sizing).")
    print(
        "  - Reasoning costs extra tokens and time; whether it pays off depends on model and task."
    )
    print(
        "  24 examples is a smoke test. Before shipping a prompt, use a few hundred (06.07, 12.01)."
    )


if __name__ == "__main__":
    run_main(main)
