"""Tests for retrieval and grounded answer generation."""

from __future__ import annotations

from grounded.answer import (
    ABSTENTION,
    Answerer,
    build_context,
    build_messages,
    extract_used_markers,
    map_citations,
)
from grounded.retriever import Retriever
from grounded.store import Hit, Record, VectorStore


def _store() -> VectorStore:
    store = VectorStore()
    store.add(
        [
            Record(
                id="sla#0",
                text="Meridian guarantees 99.9% uptime.",
                source="sla.md",
                chunk_index=0,
            ),
            Record(
                id="price#0",
                text="The Team plan costs $49 per user.",
                source="pricing.md",
                chunk_index=0,
            ),
        ],
        [[1, 0, 0], [0, 1, 0]],
    )
    return store


# --- pure helpers ---------------------------------------------------------
def test_extract_used_markers_is_ordered_and_deduped():
    assert extract_used_markers("First [2] then [1] then [2] again") == [2, 1]
    assert extract_used_markers("no citations here") == []


def test_build_context_numbers_sources():
    hits = [Hit(Record("a#0", "alpha", "a.md", 0), 0.9)]
    ctx = build_context(hits)
    assert "[1]" in ctx and "alpha" in ctx and "a.md" in ctx


def test_build_messages_has_system_and_user():
    hits = [Hit(Record("a#0", "alpha", "a.md", 0), 0.9)]
    msgs = build_messages("What is alpha?", hits)
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "What is alpha?" in msgs[1]["content"]


def test_map_citations_only_keeps_valid_markers():
    hits = [
        Hit(Record("a#0", "alpha text", "a.md", 0), 0.9),
        Hit(Record("b#0", "beta text", "b.md", 1), 0.8),
    ]
    # marker [3] is out of range and must be dropped.
    cites = map_citations("Alpha [1] and beta [2], plus bogus [3].", hits)
    assert [c.marker for c in cites] == [1, 2]
    assert cites[0].source == "a.md"
    assert cites[1].source == "b.md"


# --- retriever ------------------------------------------------------------
def test_retriever_returns_top_hit(settings, fake_llm):
    fake_llm.query_vector = [0.95, 0.05, 0.0]  # closest to the SLA record
    retriever = Retriever(_store(), settings=settings, llm=fake_llm)
    hits = retriever.retrieve("uptime?", top_k=1)
    assert hits[0].record.source == "sla.md"
    assert fake_llm.embed_calls == [["uptime?"]]


def test_retriever_drops_below_min_relevance(settings, fake_llm):
    settings.min_relevance = 0.99
    fake_llm.query_vector = [0.0, 0.0, 1.0]  # orthogonal to everything stored
    retriever = Retriever(_store(), settings=settings, llm=fake_llm)
    assert retriever.retrieve("unrelated", top_k=2) == []


# --- answerer (end to end with fakes) ------------------------------------
def test_answerer_produces_grounded_answer_with_citations(settings, fake_llm):
    fake_llm.query_vector = [1.0, 0.0, 0.0]
    fake_llm.chat_response = "Meridian guarantees 99.9% uptime for Enterprise. [1]"
    answerer = Answerer(Retriever(_store(), settings=settings, llm=fake_llm))

    answer = answerer.answer("What is the uptime SLA?")
    assert "99.9%" in answer.text
    assert answer.is_grounded
    assert answer.citations[0].source == "sla.md"
    assert len(fake_llm.chat_calls) == 1


def test_answerer_abstains_without_retrieval(settings, fake_llm):
    # Empty store -> no hits -> abstain WITHOUT spending a chat call.
    answerer = Answerer(Retriever(VectorStore(), settings=settings, llm=fake_llm))
    answer = answerer.answer("anything?")
    assert answer.text == ABSTENTION
    assert answer.citations == []
    assert fake_llm.chat_calls == []  # cost-saving abstention
