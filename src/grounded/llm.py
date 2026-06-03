"""A thin, testable wrapper around the OpenAI SDK.

Why wrap it at all? Three reasons that come straight from deploying this kind
of system for real:

1. **Reliability** — network calls fail. We retry transient errors with
   exponential backoff instead of letting one blip surface to the user.
2. **Observability** — every call is timed and costed in one place.
3. **Testability** — the underlying client is injected, so tests (and CI) run
   against a fake without a network or an API key.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import Settings, get_settings
from .observability import CallRecord, UsageTracker, estimate_cost_usd, timed

logger = logging.getLogger("grounded.llm")


class _OpenAILike(Protocol):
    """The minimal surface of the OpenAI client we depend on.

    Declaring it as a Protocol lets us swap in a fake during tests and keeps
    our coupling to the SDK explicit and small.
    """

    chat: Any
    embeddings: Any


# Errors worth retrying. We import lazily so the package can be imported (and
# unit-tested) even in an environment where ``openai`` is not installed.
def _retryable_errors() -> tuple[type[Exception], ...]:
    try:
        from openai import APIConnectionError, APITimeoutError, RateLimitError

        return (APIConnectionError, APITimeoutError, RateLimitError)
    except Exception:  # pragma: no cover - exercised only without the SDK
        return (ConnectionError, TimeoutError)


class LLMClient:
    """Wraps chat completion and embedding calls."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: _OpenAILike | None = None,
        tracker: UsageTracker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.tracker = tracker or UsageTracker()
        self._client = client or self._build_client()

    def _build_client(self) -> _OpenAILike:
        from openai import OpenAI

        if not self.settings.has_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it or add it to a .env file."
            )
        return OpenAI(
            api_key=self.settings.openai_api_key,
            timeout=self.settings.request_timeout,
            max_retries=0,  # we manage retries ourselves for full control
        )

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Run a chat completion and return the assistant's text."""

        @retry(
            retry=retry_if_exception_type(_retryable_errors()),
            wait=wait_exponential(multiplier=1, min=1, max=20),
            stop=stop_after_attempt(self.settings.max_retries),
            reraise=True,
        )
        def _call() -> Any:
            return self._client.chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                temperature=(
                    self.settings.temperature if temperature is None else temperature
                ),
                max_tokens=(
                    self.settings.max_output_tokens if max_tokens is None else max_tokens
                ),
            )

        with timed() as t:
            response = _call()

        usage = getattr(response, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", 0) or 0
        out_tok = getattr(usage, "completion_tokens", 0) or 0
        self.tracker.record(
            CallRecord(
                operation="chat",
                model=self.settings.chat_model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=t.latency_ms,
                cost_usd=estimate_cost_usd(self.settings.chat_model, in_tok, out_tok),
            )
        )
        return response.choices[0].message.content or ""

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts and return their vectors, in order."""

        if not texts:
            return []

        @retry(
            retry=retry_if_exception_type(_retryable_errors()),
            wait=wait_exponential(multiplier=1, min=1, max=20),
            stop=stop_after_attempt(self.settings.max_retries),
            reraise=True,
        )
        def _call() -> Any:
            return self._client.embeddings.create(
                model=self.settings.embedding_model,
                input=list(texts),
            )

        with timed() as t:
            response = _call()

        usage = getattr(response, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", 0) or 0
        self.tracker.record(
            CallRecord(
                operation="embed",
                model=self.settings.embedding_model,
                input_tokens=in_tok,
                output_tokens=0,
                latency_ms=t.latency_ms,
                cost_usd=estimate_cost_usd(self.settings.embedding_model, in_tok, 0),
            )
        )
        # Preserve input order; the SDK returns an ``index`` per item.
        ordered = sorted(response.data, key=lambda d: d.index)
        return [d.embedding for d in ordered]
