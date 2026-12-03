"""Pick a provider from settings. Lessons call `get_provider()` and never name a concrete class."""

from typing import Literal

from common.config import ProviderName, get_settings
from common.errors import SetupError
from common.llm.base import EmbeddingProvider, LLMProvider

EmbedderName = Literal["sentence-transformers", "ollama", "fake"]


def get_provider(name: ProviderName | None = None, model: str | None = None) -> LLMProvider:
    """Return the configured chat provider (default: Ollama)."""
    chosen = name or get_settings().provider
    if chosen == "ollama":
        from common.llm.ollama_provider import OllamaProvider

        return OllamaProvider(model=model)
    if chosen == "openai":
        from common.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(model=model)
    if chosen == "anthropic":
        from common.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(model=model)
    if chosen == "fake":
        from common.llm.fake import FakeLLM

        return FakeLLM(model=model or "fake-model")
    raise SetupError(
        problem=f"Unknown provider '{chosen}'.",
        fix="Set GENAI_PROVIDER to one of: ollama, openai, anthropic, fake.",
    )


def get_embedder(name: EmbedderName = "sentence-transformers") -> EmbeddingProvider:
    """Return an embedding provider (default: local sentence-transformers)."""
    if name == "sentence-transformers":
        from common.llm.embeddings import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder()
    if name == "ollama":
        from common.llm.ollama_provider import OllamaEmbedder

        return OllamaEmbedder()
    if name == "fake":
        from common.llm.fake import FakeEmbedder

        return FakeEmbedder()
    raise SetupError(
        problem=f"Unknown embedder '{name}'.",
        fix="Use one of: sentence-transformers, ollama, fake.",
    )
