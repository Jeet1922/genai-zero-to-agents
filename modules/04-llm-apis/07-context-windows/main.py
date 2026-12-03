"""04.07: Context windows and context management strategies.

Shows how a long support conversation grows token by token (and cost with it), then compares
two ways to stay inside a budget: a sliding window that drops old turns, and summarizing old
turns with the model. Both are tested on whether the assistant still remembers the order number
from turn 1. Ends with a small "lost in the middle" probe: the same fact placed at the start,
middle, or end of a long document.

Run it with:
    uv run python modules/04-llm-apis/07-context-windows/main.py
"""

from common import run_main
from common.config import DATA_DIR
from common.llm import LLMProvider, Message, get_provider
from common.utils import banner, show, step, table

SYSTEM = Message.system(
    "You are a support assistant for Harbor & Pine Outfitters. Answer briefly using the conversation."
)
BUDGET_TOKENS = 600


def approx_tokens(messages: list[Message]) -> int:
    """~4 characters per token plus ~4 tokens of per-message overhead (role markers)."""
    return sum(len(m.content) // 4 + 4 for m in messages)


def long_conversation() -> list[Message]:
    msgs = [
        Message.user(
            "Hi, I'm Dana. My order is HP-482913: a Summit 45L Pack and a Drift 20F Sleeping Bag."
        ),
        Message.assistant("Thanks Dana, I have order HP-482913 open."),
    ]
    topics = [
        "the pack's hip belt",
        "sleeping bag temperature ratings",
        "how to wash down",
        "torso length",
        "rain covers",
        "trekking pole length",
        "boot break-in",
        "water filters",
        "stove fuel",
        "the return window",
        "repair options",
        "gift cards",
    ]
    for topic in topics:
        msgs.append(
            Message.user(
                f"Quick question about {topic}: what do you recommend for a three-day trip in the mountains with variable weather?"
            )
        )
        msgs.append(
            Message.assistant(
                f"For {topic}, choose gear rated for the coldest night you expect, test it at home first, and pack a backup plan in case the weather turns. Our store staff can help with fitting."
            )
        )
    return msgs


def sliding_window(history: list[Message], budget: int) -> list[Message]:
    kept: list[Message] = []
    for m in reversed(history):
        if approx_tokens([SYSTEM, *kept, m]) > budget:
            break
        kept.insert(0, m)
    return [SYSTEM, *kept]


def summarize_then_window(
    llm: LLMProvider, history: list[Message], budget: int, keep_recent: int = 4
) -> list[Message]:
    old, recent = history[:-keep_recent], history[-keep_recent:]
    transcript = "\n".join(f"{m.role}: {m.content}" for m in old)
    summary = llm.chat(
        [
            Message.system(
                "Summarize this support conversation in 2 sentences. Always keep names, order numbers, and products."
            ),
            Message.user(transcript),
        ],
        temperature=0,
        max_tokens=120,
    ).content.strip()
    compacted = [SYSTEM, Message.system(f"Summary of earlier conversation: {summary}"), *recent]
    return (
        compacted if approx_tokens(compacted) <= budget else sliding_window(compacted[1:], budget)
    )


def main(provider: LLMProvider | None = None) -> None:
    banner("04.07 Context windows and context management")
    llm = provider or get_provider()
    show("provider / model", f"{llm.name} / {llm.model}")
    history = long_conversation()
    question = Message.user("What is my order number? Reply with just the order number.")

    step(1, "Every turn resends everything before it")
    rows, cumulative = [], 0
    for turns in (1, 5, 10, 13):
        sent = approx_tokens([SYSTEM, *history[: 2 * turns], question])
        cumulative = sum(
            approx_tokens([SYSTEM, *history[: 2 * t], question]) for t in range(1, turns + 1)
        )
        rows.append([turns, sent, cumulative])
    table(["turns so far", "tokens in this request", "tokens billed so far"], rows)
    print("  Request size grows linearly with turns, so total billed tokens grow quadratically.")

    step(2, f"Fit a {BUDGET_TOKENS}-token budget, then ask about turn 1")
    strategies = {
        "everything (over budget)": [SYSTEM, *history],
        "sliding window": sliding_window(history, BUDGET_TOKENS),
        "summary + recent turns": summarize_then_window(llm, history, BUDGET_TOKENS),
    }
    rows = []
    for name, context in strategies.items():
        answer = llm.chat([*context, question], temperature=0, max_tokens=20).content.strip()
        rows.append(
            [
                name,
                approx_tokens(context),
                len(context),
                answer[:30],
                "yes" if "HP-482913" in answer else "no",
            ]
        )
    table(["strategy", "tokens", "messages", "answer", "correct"], rows)
    show("summary used", strategies["summary + recent turns"][1].content[:160])

    step(3, "Position matters: the same fact at the start, middle, or end")
    guide = (DATA_DIR / "field-guide.txt").read_text(encoding="utf-8")
    fact = "Store note: the warehouse door code this week is 4417."
    paragraphs = guide.split("\n\n")
    rows = []
    for position, index in (
        ("start", 0),
        ("middle", len(paragraphs) // 2),
        ("end", len(paragraphs)),
    ):
        doc = "\n\n".join([*paragraphs[:index], fact, *paragraphs[index:]])
        reply = llm.chat(
            [
                Message.user(
                    f"{doc}\n\nWhat is the warehouse door code? Reply with just the number."
                )
            ],
            temperature=0,
            max_tokens=10,
        ).content
        rows.append(
            [
                position,
                approx_tokens([Message.user(doc)]),
                reply.strip()[:12],
                "yes" if "4417" in reply else "no",
            ]
        )
    table(["fact position", "doc tokens", "answer", "found"], rows)
    print("  One probe proves little; run many positions and facts before trusting long contexts.")


if __name__ == "__main__":
    run_main(main)
