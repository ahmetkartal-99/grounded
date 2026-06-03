"""Splitting documents into overlapping chunks.

Chunking is the single most underrated lever in a RAG system: too big and
retrieval drags in irrelevant text and dilutes the answer; too small and you
lose the context a claim needs to make sense. This implementation favours
natural boundaries (paragraphs, then sentences) and keeps a small overlap so a
fact that straddles a boundary is never cut in half.

It is deliberately pure-stdlib: no model calls, no dependencies, so it is fast
and trivial to test.
"""

from __future__ import annotations

import re

# Split on blank lines (paragraphs) first, then sentence-ish boundaries.
_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _split_long(segment: str, max_len: int) -> list[str]:
    """Hard-split a segment that is itself longer than ``max_len``.

    We try sentence boundaries first and only fall back to a hard character
    cut when a single "sentence" is still too long (e.g. a giant table row).
    """

    if len(segment) <= max_len:
        return [segment]

    pieces: list[str] = []
    buffer = ""
    for sentence in _SENTENCE.split(segment):
        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(candidate) <= max_len:
            buffer = candidate
            continue
        if buffer:
            pieces.append(buffer)
        # The sentence alone may still exceed max_len — cut it hard.
        while len(sentence) > max_len:
            pieces.append(sentence[:max_len])
            sentence = sentence[max_len:]
        buffer = sentence
    if buffer:
        pieces.append(buffer)
    return pieces


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    """Split ``text`` into overlapping chunks of roughly ``chunk_size`` chars.

    Args:
        text: The raw document text.
        chunk_size: Target maximum characters per chunk.
        chunk_overlap: Characters carried over from the end of one chunk into
            the start of the next, to preserve cross-boundary context.

    Returns:
        A list of non-empty chunk strings.
    """

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    # Build a flat list of paragraph-sized units, hard-splitting any that are
    # already too large on their own.
    units: list[str] = []
    for paragraph in _PARAGRAPH.split(text):
        paragraph = paragraph.strip()
        if paragraph:
            units.extend(_split_long(paragraph, chunk_size))

    sep = "\n\n"
    chunks: list[str] = []
    buffer = ""
    for unit in units:
        candidate = f"{buffer}{sep}{unit}".strip() if buffer else unit
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue
        # ``candidate`` overflowed, and (since a lone unit always fits) buffer
        # is non-empty here. Flush it and seed the next chunk with an overlap
        # tail — capped so tail + unit never exceeds chunk_size.
        chunks.append(buffer)
        tail = buffer[-chunk_overlap:] if chunk_overlap else ""
        room = chunk_size - len(unit) - len(sep)
        if room <= 0:
            tail = ""
        elif len(tail) > room:
            tail = tail[-room:]
        buffer = f"{tail}{sep}{unit}".strip() if tail else unit
    if buffer:
        chunks.append(buffer)

    return chunks
