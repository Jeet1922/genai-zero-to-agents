"""04.03: Streaming responses.

Prints a reply token-chunk by token-chunk as it is generated, measures time-to-first-token
(TTFT) against total time, compares that with a non-streaming call, and runs two streams
concurrently with asyncio. Streaming does not make generation faster; it makes waiting shorter.

Run it with:
    uv run python modules/04-llm-apis/03-streaming/main.py
"""

import asyncio
import time

from common import run_main
from common.llm import LLMProvider, Message, get_provider
from common.utils import banner, show, step

PROMPT = [
    Message.system("You are a support assistant for an outdoor gear store. Be concise."),
    Message.user("Give three tips for keeping a tent dry in heavy rain, as a numbered list."),
]


def stream_and_time(
    llm: LLMProvider, messages: list[Message], echo: bool = True
) -> tuple[str, float, float, int]:
    """Return (text, seconds to first chunk, total seconds, chunk count)."""
    start = time.perf_counter()
    first: float | None = None
    parts: list[str] = []
    for chunk in llm.stream(messages, temperature=0, max_tokens=160):
        if first is None:
            first = time.perf_counter() - start
        parts.append(chunk)
        if echo:
            print(chunk, end="", flush=True)  # flush: show it now, not when the buffer fills
    if echo:
        print()
    total = time.perf_counter() - start
    return "".join(parts), first or total, total, len(parts)


async def two_streams(llm: LLMProvider) -> list[tuple[str, float]]:
    async def one(label: str, question: str) -> tuple[str, float]:
        start = time.perf_counter()
        async for _chunk in llm.astream([Message.user(question)], temperature=0, max_tokens=60):
            pass  # a real UI would render each chunk here
        return label, time.perf_counter() - start

    return await asyncio.gather(
        one("A", "In one sentence: how do I seal a tent seam?"),
        one("B", "In one sentence: how do I clean a water filter?"),
    )


def main(provider: LLMProvider | None = None) -> None:
    banner("04.03 Streaming responses")
    llm = provider or get_provider()
    show("provider / model", f"{llm.name} / {llm.model}")

    step(1, "Stream the reply as it is generated")
    print("  ", end="")
    text, ttft, total, chunks = stream_and_time(llm, PROMPT)
    show("chunks received", chunks)
    show("time to first token", f"{ttft:.2f} s")
    show("total time", f"{total:.2f} s")
    show("chars per second", f"{len(text) / max(total - ttft, 1e-9):.0f}")

    step(2, "The same request without streaming")
    start = time.perf_counter()
    reply = llm.chat(PROMPT, temperature=0, max_tokens=160)
    waited = time.perf_counter() - start
    show("time until anything is shown", f"{waited:.2f} s")
    show("same text as the stream?", reply.content.strip() == text.strip())
    show("perceived wait saved", f"{waited - ttft:.2f} s")

    step(3, "Two streams at once with asyncio")
    start = time.perf_counter()
    results = asyncio.run(two_streams(llm))
    for label, seconds in results:
        show(f"stream {label}", f"{seconds:.2f} s")
    show("wall time for both", f"{time.perf_counter() - start:.2f} s")
    print("  A local Ollama server may process requests one at a time (OLLAMA_NUM_PARALLEL);")
    print("  cloud APIs serve them in parallel, so wall time approaches the slower stream.")


if __name__ == "__main__":
    run_main(main)
