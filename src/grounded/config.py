"""Typed application configuration.

All settings are read from the environment (or a local ``.env`` file) so the
same code runs unchanged on a laptop, in CI, and in a customer's cloud. Nothing
here is hard-coded except sensible defaults.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the grounded service."""

    model_config = SettingsConfigDict(
        env_prefix="GROUNDED_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- OpenAI -----------------------------------------------------------
    # Read from OPENAI_API_KEY (no prefix) to match the convention the
    # official SDK and most tooling already expect.
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # --- Generation -------------------------------------------------------
    # Low temperature keeps answers faithful to the retrieved context, which
    # is what we want for a system whose whole job is to not make things up.
    temperature: float = 0.1
    max_output_tokens: int = 700

    # --- Retrieval --------------------------------------------------------
    top_k: int = 5
    chunk_size: int = 1000          # characters per chunk
    chunk_overlap: int = 150        # characters shared between chunks
    min_relevance: float = 0.0      # drop chunks below this cosine score

    # --- Storage ----------------------------------------------------------
    store_path: Path = Path("data/index")

    # --- Reliability ------------------------------------------------------
    request_timeout: float = 30.0
    max_retries: int = 4

    @property
    def has_api_key(self) -> bool:
        return bool(self.openai_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Cached so that importing config in many modules does not re-parse the
    environment every time. Call ``get_settings.cache_clear()`` in tests that
    need to override the environment.
    """

    return Settings()
