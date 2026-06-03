"""The ingestion pipeline: documents in, searchable index out.

Walks a directory of text/markdown files, splits each into overlapping chunks,
embeds them in batches, and writes the result to the vector store. Re-running
it rebuilds the index from scratch, which keeps behaviour predictable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_text
from .config import Settings, get_settings
from .llm import LLMClient
from .store import Record, VectorStore

logger = logging.getLogger("grounded.ingest")

SUPPORTED_SUFFIXES = {".md", ".txt", ".markdown", ".text"}
EMBED_BATCH_SIZE = 64


@dataclass
class IngestResult:
    files: int
    chunks: int
    index_path: Path


def _iter_documents(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)


def ingest(
    source: Path | str,
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
) -> IngestResult:
    """Build a vector index from the documents under ``source``."""

    settings = settings or get_settings()
    llm = llm or LLMClient(settings)

    root = Path(source)
    files = _iter_documents(root)
    if not files:
        raise FileNotFoundError(f"No supported documents found under {root}")

    records: list[Record] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        source_name = str(path.relative_to(root) if root.is_dir() else path.name)
        for i, chunk in enumerate(chunks):
            records.append(
                Record(
                    id=f"{source_name}#{i}",
                    text=chunk,
                    source=source_name,
                    chunk_index=i,
                )
            )
        logger.info("Chunked %s into %d chunks", source_name, len(chunks))

    if not records:
        raise ValueError("Documents were found but produced no chunks (all empty?)")

    # Embed in batches to stay well within request limits and keep memory flat.
    store = VectorStore()
    for start in range(0, len(records), EMBED_BATCH_SIZE):
        batch = records[start : start + EMBED_BATCH_SIZE]
        vectors = llm.embed([r.text for r in batch])
        store.add(batch, vectors)
        logger.info("Embedded %d/%d chunks", min(start + len(batch), len(records)), len(records))

    store.save(settings.store_path)
    return IngestResult(files=len(files), chunks=len(records), index_path=settings.store_path)
