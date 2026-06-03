"""Tests for text chunking — pure logic, no model calls."""

from __future__ import annotations

import pytest

from grounded.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_text_is_a_single_chunk():
    chunks = chunk_text("A short paragraph.", chunk_size=1000)
    assert chunks == ["A short paragraph."]


def test_chunks_respect_max_size():
    text = "\n\n".join(f"Paragraph number {i} with some filler words." for i in range(60))
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_overlap_preserves_context_between_chunks():
    text = "\n\n".join(f"Sentence {i} carries unique token X{i}." for i in range(40))
    chunks = chunk_text(text, chunk_size=160, chunk_overlap=60)
    # Consecutive chunks should share some trailing/leading text.
    overlaps = [
        bool(set(a[-60:].split()) & set(b[:60].split()))
        for a, b in zip(chunks, chunks[1:], strict=False)
    ]
    assert any(overlaps)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, chunk_overlap=100)


def test_oversized_single_paragraph_is_hard_split():
    text = "word " * 1000  # one giant paragraph, no blank lines
    chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
