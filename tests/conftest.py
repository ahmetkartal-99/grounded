"""Shared test fixtures.

The key idea: every test runs with a ``FakeLLM`` injected in place of the real
OpenAI client, so the whole suite is deterministic and needs no API key or
network. That's what makes it safe to run on every commit in CI.
"""

from __future__ import annotations

import pytest

from grounded.config import Settings
from grounded.observability import UsageTracker


class FakeLLM:
    """Stand-in for ``LLMClient`` with the same surface the code depends on."""

    def __init__(self, chat_response: str = "", query_vector: list[float] | None = None) -> None:
        self.chat_response = chat_response
        self.query_vector = query_vector or [1.0, 0.0, 0.0]
        self.tracker = UsageTracker()
        self.chat_calls: list[list[dict]] = []
        self.embed_calls: list[list[str]] = []

    def embed(self, texts):
        self.embed_calls.append(list(texts))
        return [list(self.query_vector) for _ in texts]

    def chat(self, messages, **kwargs) -> str:
        self.chat_calls.append(messages)
        return self.chat_response


@pytest.fixture
def settings() -> Settings:
    # Construct directly so tests don't depend on the ambient environment.
    return Settings(top_k=5, min_relevance=0.0)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
