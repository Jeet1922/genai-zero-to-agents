"""04.01: Chat completions with Ollama, OpenAI, and Anthropic through ONE provider abstraction.

First calls the local Ollama server with a raw HTTP request, to show exactly what goes over
the wire. Then makes the same call through common.llm, where a Protocol (LLMProvider) hides
the provider-specific request and response formats. Switching to OpenAI or Anthropic is a
.env change, not a code change.

Run it with:
    uv run python modules/04-llm-apis/01-chat-completions/main.py
    GENAI_PROVIDER=anthropic uv run python modules/04-llm-apis/01-chat-completions/main.py
"""

import json

import httpx2

from common import SetupError, run_main
from common.config import get_settings
from common.llm import LLMProvider, Message, get_provider
from common.utils import banner, show, step

QUESTION = (
    "A customer's tent pole snapped on the first night. In one sentence, what should support offer?"
)


def raw_ollama_chat(question: str) -> dict[str, object]:
    """One chat request to Ollama's REST API with no SDK: JSON in, JSON out."""
    settings = get_settings()
    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "user", "content": question}],
        "stream": False,
        "options": {"temperature": 0},
    }
    try:
        response = httpx2.post(
            f"{settings.ollama_host}/api/chat", json=payload, timeout=settings.request_timeout_s
        )
    except httpx2.TransportError as err:
        raise SetupError(
            f"Ollama is not reachable at {settings.ollama_host}.",
            "Start it with 'ollama serve', then run 'make doctor'.",
        ) from err
    if response.status_code == 404:
        raise SetupError(
            f"Model '{settings.ollama_model}' is not pulled.",
            f"Run: ollama pull {settings.ollama_model}",
        )
    response.raise_for_status()
    return dict(response.json())


def main(provider: LLMProvider | None = None) -> None:
    banner("04.01 Chat completions through one provider abstraction")
    settings = get_settings()

    if provider is None and settings.provider == "ollama":
        step(1, "The raw HTTP call (Ollama /api/chat)")
        body = raw_ollama_chat(QUESTION)
        show("request", f"POST {settings.ollama_host}/api/chat  model={settings.ollama_model}")
        show("response keys", sorted(body))
        show("message.content", str(body["message"]["content"]).strip()[:200])  # type: ignore[index]
        show("tokens in / out", f"{body.get('prompt_eval_count')} / {body.get('eval_count')}")
        show("server time", f"{int(body.get('total_duration', 0)) / 1e9:.2f} s")  # type: ignore[arg-type]
    else:
        step(1, "The raw HTTP call (skipped: provider is not Ollama)")

    step(2, "The same request through the LLMProvider Protocol")
    llm = provider or get_provider()
    show("provider / model", f"{llm.name} / {llm.model}")
    reply = llm.chat([Message.user(QUESTION)], temperature=0)
    show("reply", reply.content.strip()[:200])
    show("usage", reply.usage)
    show("latency", f"{reply.latency_ms:.0f} ms")

    step(3, "What the abstraction translated for you")
    print(
        "  Ollama:    messages=[{role, content}], options={temperature}, reply in message.content"
    )
    print(
        "  OpenAI:    chat.completions.create(messages=..., temperature=...), reply in choices[0].message.content"
    )
    print(
        "  Anthropic: messages.create(system=..., messages=..., max_tokens=...), reply in content[0].text"
    )
    print("  Lessons only ever see Message, ChatResponse, and Usage from common.llm.base.")

    step(4, "Requests are stateless: the model remembers nothing between calls")
    first = llm.chat(
        [Message.user("My order number is HP-207604. Reply with just 'noted'.")], temperature=0
    )
    second = llm.chat(
        [Message.user("What is my order number? If you don't know, say 'unknown'.")], temperature=0
    )
    show("call 1 reply", first.content.strip()[:80])
    show("call 2 reply", second.content.strip()[:80])
    print("  The second call never saw the first. 04.02 sends the history explicitly.")

    step(5, "Messages are plain data")
    print(
        "  "
        + json.dumps(
            [
                m.model_dump(exclude_defaults=True)
                for m in [Message.system("Be brief."), Message.user("Hi")]
            ]
        )
    )


if __name__ == "__main__":
    run_main(main)
