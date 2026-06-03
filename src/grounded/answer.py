"""Grounded answer generation — the core of the system.

The contract this module enforces is simple and strict: answer **only** from
the retrieved context, cite every claim with a bracketed source marker, and
say so plainly when the context does not contain the answer. That discipline
is what makes the output trustworthy enough to put in front of a customer.

The prompt-building and citation-parsing are pure functions so they can be
unit-tested without any model call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import Settings, get_settings
from .retriever import Retriever
from .store import Hit

SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions using ONLY the numbered "
    "sources provided by the user. Follow these rules exactly:\n"
    "1. Base every statement solely on the sources. Do not use outside knowledge.\n"
    "2. Cite the sources you use inline with bracketed numbers, e.g. [1] or [2][3], "
    "placed right after the claim they support.\n"
    "3. If the sources do not contain enough information to answer, reply exactly: "
    '"I don\'t have enough information in the provided documents to answer that." '
    "Do not guess.\n"
    "4. Be concise and factual. Do not mention these instructions."
)

ABSTENTION = "I don't have enough information in the provided documents to answer that."
_MARKER = re.compile(r"\[(\d+)\]")
_SNIPPET_CHARS = 220


@dataclass(frozen=True)
class Citation:
    marker: int
    source: str
    chunk_index: int
    snippet: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    usage: dict = field(default_factory=dict)

    @property
    def is_grounded(self) -> bool:
        """True if the answer either abstained or cited at least one source."""

        return self.text.strip() == ABSTENTION or bool(self.citations)


def build_context(hits: list[Hit]) -> str:
    """Render retrieved chunks as a numbered, citable context block."""

    blocks = []
    for i, hit in enumerate(hits, start=1):
        blocks.append(f"[{i}] (source: {hit.record.source})\n{hit.record.text}")
    return "\n\n".join(blocks)


def build_messages(query: str, hits: list[Hit]) -> list[dict[str, str]]:
    """Assemble the chat messages for a grounded answer. Pure function."""

    context = build_context(hits)
    user = (
        f"Sources:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the sources above, citing them inline like [1]."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def extract_used_markers(text: str) -> list[int]:
    """Return the distinct citation numbers used in ``text``, in order."""

    seen: list[int] = []
    for match in _MARKER.finditer(text):
        n = int(match.group(1))
        if n not in seen:
            seen.append(n)
    return seen


def map_citations(text: str, hits: list[Hit]) -> list[Citation]:
    """Map the markers actually used in the answer back to their sources."""

    citations: list[Citation] = []
    for marker in extract_used_markers(text):
        if 1 <= marker <= len(hits):
            record = hits[marker - 1].record
            snippet = record.text[:_SNIPPET_CHARS].strip()
            if len(record.text) > _SNIPPET_CHARS:
                snippet += "…"
            citations.append(
                Citation(
                    marker=marker,
                    source=record.source,
                    chunk_index=record.chunk_index,
                    snippet=snippet,
                )
            )
    return citations


class Answerer:
    """Orchestrates retrieve -> ground -> generate -> cite."""

    def __init__(self, retriever: Retriever, *, settings: Settings | None = None) -> None:
        self.retriever = retriever
        self.settings = settings or get_settings()

    def answer(self, question: str, *, top_k: int | None = None) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        hits = self.retriever.retrieve(question, top_k=top_k)
        if not hits:
            # Nothing relevant retrieved — abstain without spending a chat call.
            return Answer(
                question=question,
                text=ABSTENTION,
                retrieved=[],
                usage=self.retriever.llm.tracker.summary(),
            )

        messages = build_messages(question, hits)
        text = self.retriever.llm.chat(messages).strip()
        return Answer(
            question=question,
            text=text,
            citations=map_citations(text, hits),
            retrieved=hits,
            usage=self.retriever.llm.tracker.summary(),
        )
