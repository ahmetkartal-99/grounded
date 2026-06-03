"""Query-time retrieval.

Thin layer that turns a natural-language question into the handful of chunks
most likely to answer it: embed the query, search the store, drop anything
below the relevance floor. Kept separate from answer generation so retrieval
quality can be measured and tuned on its own.
"""

from __future__ import annotations

from .config import Settings, get_settings
from .llm import LLMClient
from .store import Hit, VectorStore


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        *,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(self.settings)

    def retrieve(self, query: str, *, top_k: int | None = None) -> list[Hit]:
        query = query.strip()
        if not query:
            return []
        k = top_k or self.settings.top_k
        query_vector = self.llm.embed([query])[0]
        hits = self.store.search(query_vector, top_k=k)
        return [h for h in hits if h.score >= self.settings.min_relevance]
