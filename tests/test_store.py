"""Tests for the numpy vector store."""

from __future__ import annotations

import pytest

from grounded.store import Record, VectorStore


def _records(n: int) -> list[Record]:
    return [Record(id=f"d#{i}", text=f"text {i}", source="d.md", chunk_index=i) for i in range(n)]


def test_search_ranks_by_cosine_similarity():
    store = VectorStore()
    store.add(_records(3), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    hits = store.search([0.9, 0.1, 0.0], top_k=2)
    assert [h.record.chunk_index for h in hits] == [0, 1]
    assert hits[0].score > hits[1].score


def test_search_on_empty_store_returns_nothing():
    assert VectorStore().search([1, 0, 0], top_k=5) == []


def test_magnitude_does_not_affect_ranking():
    # Cosine similarity ignores vector length; a longer vector in the same
    # direction should still win over an orthogonal one.
    store = VectorStore()
    store.add(_records(2), [[10, 0, 0], [0, 1, 0]])
    hits = store.search([1, 0, 0], top_k=1)
    assert hits[0].record.chunk_index == 0


def test_dimension_mismatch_raises():
    store = VectorStore()
    store.add(_records(1), [[1, 0, 0]])
    with pytest.raises(ValueError):
        store.add(_records(1), [[1, 0]])


def test_save_and_load_round_trip(tmp_path):
    store = VectorStore()
    store.add(_records(3), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    path = tmp_path / "index"
    store.save(path)

    loaded = VectorStore.load(path)
    assert len(loaded) == 3
    assert loaded.dim == 3
    hits = loaded.search([0, 0, 1], top_k=1)
    assert hits[0].record.id == "d#2"


def test_load_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        VectorStore.load(tmp_path / "does_not_exist")
