"""A small, dependency-light vector store.

This is a pure-numpy cosine-similarity index that persists to disk. It is
intentionally simple — no external service to stand up — so the whole project
runs on a laptop in seconds and the retrieval maths is right there to read.

For production scale you would swap this class for pgvector, Pinecone, or a
managed vector DB; the rest of the codebase only depends on the ``add`` /
``search`` interface, so that swap is a single-file change. That separation is
the point: prove the idea with something trivial, then upgrade the storage
without rewriting the application.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Record:
    """A single retrievable chunk and where it came from."""

    id: str
    text: str
    source: str
    chunk_index: int


@dataclass(frozen=True)
class Hit:
    """A retrieved record together with its similarity score."""

    record: Record
    score: float


class VectorStore:
    """In-memory cosine-similarity store with JSON + .npy persistence."""

    def __init__(self) -> None:
        self._records: list[Record] = []
        self._matrix: np.ndarray | None = None  # shape (n, dim), L2-normalised

    def __len__(self) -> int:
        return len(self._records)

    @property
    def dim(self) -> int | None:
        return None if self._matrix is None else int(self._matrix.shape[1])

    def add(self, records: list[Record], vectors: list[list[float]]) -> None:
        """Add records and their embedding vectors to the index."""

        if len(records) != len(vectors):
            raise ValueError("records and vectors must be the same length")
        if not records:
            return

        new = _normalise(np.asarray(vectors, dtype=np.float32))
        if self._matrix is None:
            self._matrix = new
        else:
            if new.shape[1] != self._matrix.shape[1]:
                raise ValueError(
                    f"embedding dim {new.shape[1]} != index dim {self._matrix.shape[1]}"
                )
            self._matrix = np.vstack([self._matrix, new])
        self._records.extend(records)

    def search(self, query_vector: list[float], top_k: int = 5) -> list[Hit]:
        """Return the ``top_k`` most similar records to ``query_vector``."""

        if self._matrix is None or not self._records:
            return []

        q = _normalise(np.asarray([query_vector], dtype=np.float32))[0]
        scores = self._matrix @ q  # cosine similarity (both sides normalised)
        k = min(top_k, len(self._records))
        # argpartition is O(n) vs a full sort; we sort only the top-k slice.
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [Hit(record=self._records[i], score=float(scores[i])) for i in top_idx]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: Path | str) -> None:
        """Persist the index to ``<path>.npy`` and ``<path>.json``."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        matrix = self._matrix if self._matrix is not None else np.zeros((0, 0), np.float32)
        np.save(path.with_suffix(".npy"), matrix)
        path.with_suffix(".json").write_text(
            json.dumps([asdict(r) for r in self._records], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str) -> VectorStore:
        """Load an index previously written by :meth:`save`."""

        path = Path(path)
        store = cls()
        records_file = path.with_suffix(".json")
        matrix_file = path.with_suffix(".npy")
        if not records_file.exists() or not matrix_file.exists():
            raise FileNotFoundError(
                f"No index found at {path}. Run `grounded ingest` first."
            )
        store._records = [Record(**r) for r in json.loads(records_file.read_text("utf-8"))]
        matrix = np.load(matrix_file)
        store._matrix = matrix if matrix.size else None
        return store


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows so a dot product equals cosine similarity."""

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid divide-by-zero on empty vectors
    return matrix / norms
