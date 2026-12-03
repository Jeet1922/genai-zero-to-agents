"""Course-wide settings, loaded from environment variables and an optional `.env` file.

Every setting has a working default, so a learner with no `.env` gets the free local setup.
Variables use the `GENAI_` prefix, except provider API keys, which use the names the
provider SDKs already expect (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

ProviderName = Literal["ollama", "openai", "anthropic", "fake"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GENAI_",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider: ProviderName = "ollama"

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_embed_model: str = "nomic-embed-text"

    openai_model: str = "gpt-4o-mini"
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "GENAI_OPENAI_API_KEY")
    )

    anthropic_model: str = "claude-haiku-4-5"
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "GENAI_ANTHROPIC_API_KEY"),
    )

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    request_timeout_s: float = 120.0
    cache_dir: Path = REPO_ROOT / ".cache"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings. Tests call `get_settings.cache_clear()` after changing env."""
    return Settings()
