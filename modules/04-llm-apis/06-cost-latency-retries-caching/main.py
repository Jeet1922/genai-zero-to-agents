"""04.06: Cost, latency, rate limits, retries with exponential backoff, and caching.

Measures latency percentiles and token usage for a real request, turns usage into a monthly
cost estimate for several model price points, retries a rate-limited call with tenacity's
jittered exponential backoff, and adds a disk cache keyed by a hash of the request.

Run it with:
    uv run python modules/04-llm-apis/06-cost-latency-retries-caching/main.py
"""

import hashlib
import json
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from common import exit_missing, run_main
from common.config import get_settings
from common.llm import ChatResponse, LLMProvider, Message, get_provider
from common.utils import banner, show, step, table

try:
    from tenacity import (
        Retrying,
        retry_if_exception_type,
        stop_after_attempt,
        wait_random_exponential,
    )
except ImportError as exc:
    exit_missing(exc, "llm")

# Illustrative list prices in USD per million tokens (input, output). Check your provider's page.
PRICES = {
    "small hosted model": (0.15, 0.60),
    "mid-size hosted model": (1.00, 4.00),
    "large hosted model": (5.00, 20.00),
    "local (Ollama)": (0.0, 0.0),
}
REQUEST = [
    Message.system("Summarize the support ticket in one sentence for an agent dashboard."),
    Message.user(
        "I ordered the Ridgeline 2P Tent 9 days ago and tracking still says label created. I leave for a trip on Friday. Can you expedite or send a replacement?"
    ),
]


class RateLimitError(Exception):
    """Stands in for an HTTP 429 from a provider."""


class FlakyProvider:
    """Fails the first `failures` calls with RateLimitError, then delegates."""

    def __init__(self, inner: LLMProvider, failures: int) -> None:
        self.inner, self.failures, self.attempts = inner, failures, 0
        self.name, self.model = inner.name, inner.model

    def chat(self, messages: Sequence[Message], **kwargs: Any) -> ChatResponse:
        self.attempts += 1
        if self.attempts <= self.failures:
            raise RateLimitError("429 Too Many Requests")
        return self.inner.chat(messages, **kwargs)


class DiskCache:
    """Exact-match response cache: same model + messages + parameters -> same stored reply."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(model: str, messages: Sequence[Message], **params: Any) -> str:
        payload = json.dumps(
            {"model": model, "messages": [m.model_dump() for m in messages], "params": params},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def chat(
        self, llm: LLMProvider, messages: Sequence[Message], **params: Any
    ) -> tuple[ChatResponse, bool]:
        path = self.folder / f"{self.key(llm.model, messages, **params)}.json"
        if path.exists():
            return ChatResponse.model_validate_json(path.read_text(encoding="utf-8")), True
        reply = llm.chat(messages, **params)
        path.write_text(reply.model_dump_json(), encoding="utf-8")
        return reply, False


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(p / 100 * len(ordered) + 0.5) - 1))]


def main(provider: LLMProvider | None = None, cache_dir: Path | None = None) -> None:
    banner("04.06 Cost, latency, retries, caching")
    llm = provider or get_provider()
    show("provider / model", f"{llm.name} / {llm.model}")

    step(1, "Latency and tokens over 8 identical requests")
    latencies, usage = [], []
    for _ in range(8):
        start = time.perf_counter()
        reply = llm.chat(REQUEST, temperature=0, max_tokens=60)
        latencies.append((time.perf_counter() - start) * 1000)
        usage.append(reply.usage)
    show(
        "p50 / p95 / max (ms)",
        f"{percentile(latencies, 50):.0f} / {percentile(latencies, 95):.0f} / {max(latencies):.0f}",
    )
    show(
        "mean / stdev (ms)",
        f"{statistics.mean(latencies):.0f} / {statistics.pstdev(latencies):.0f}",
    )
    tokens_in = statistics.mean(u.input_tokens for u in usage if u)
    tokens_out = statistics.mean(u.output_tokens for u in usage if u)
    show("tokens in / out per request", f"{tokens_in:.0f} / {tokens_out:.0f}")
    show("sample reply", reply.content.strip()[:120])

    step(2, "Cost at 10,000 tickets per day")
    rows = []
    for name, (p_in, p_out) in PRICES.items():
        per_request = tokens_in / 1e6 * p_in + tokens_out / 1e6 * p_out
        rows.append(
            [
                name,
                f"${p_in:.2f} / ${p_out:.2f}",
                f"${per_request * 1000:.4f}",
                f"${per_request * 10_000 * 30:,.2f}",
            ]
        )
    table(["price point", "per 1M in / out", "per 1k requests", "per month"], rows)
    print("  Local inference has no per-token price, but it has hardware, power, and ops costs.")

    step(3, "Retry a rate-limited call: exponential backoff with jitter")
    flaky = FlakyProvider(llm, failures=2)
    waits: list[float] = []
    retrying = Retrying(
        retry=retry_if_exception_type(RateLimitError),  # only retry what can succeed later
        wait=wait_random_exponential(
            multiplier=0.1, max=2
        ),  # random wait in [0, 0.1 * 2^n], capped
        stop=stop_after_attempt(5),
        before_sleep=lambda state: waits.append(
            state.next_action.sleep if state.next_action else 0.0
        ),
        reraise=True,
    )
    reply = retrying(flaky.chat, REQUEST, temperature=0, max_tokens=60)
    show("attempts", flaky.attempts)
    show("waits before retries (s)", [round(w, 3) for w in waits])
    show("final reply received", bool(reply.content))

    step(4, "Cache identical requests")
    cache = DiskCache(cache_dir or get_settings().cache_dir / "llm-cache")
    question = [Message.user("In five words: what does a tent footprint do?")]
    for attempt in (1, 2):
        start = time.perf_counter()
        reply, hit = cache.chat(llm, question, temperature=0, max_tokens=30)
        show(
            f"call {attempt}",
            f"{'HIT ' if hit else 'MISS'} {(time.perf_counter() - start) * 1000:.1f} ms  {reply.content.strip()[:50]!r}",
        )
    print(
        "  Only cache deterministic requests (temperature 0). Key on everything that changes the answer."
    )


if __name__ == "__main__":
    run_main(main)
