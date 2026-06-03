"""HTTP API for grounded.

Exposes the answer engine over a small, well-typed REST surface and serves the
single-page web UI. The app loads the index once at startup and reuses it
across requests.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__
from .answer import Answer, Answerer
from .config import get_settings
from .llm import LLMClient
from .retriever import Retriever
from .store import VectorStore

logger = logging.getLogger("grounded.api")

app = FastAPI(
    title="grounded",
    version=__version__,
    description="Ask questions over your documents and get answers with citations.",
)

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What is the refund window?"])
    top_k: int | None = Field(default=None, ge=1, le=20)


class CitationOut(BaseModel):
    marker: int
    source: str
    chunk_index: int
    snippet: str


class RetrievedOut(BaseModel):
    source: str
    chunk_index: int
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    is_grounded: bool
    citations: list[CitationOut]
    retrieved: list[RetrievedOut]
    usage: dict


# ---------------------------------------------------------------------------
# Wiring (loaded once, lazily)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _store() -> VectorStore:
    settings = get_settings()
    return VectorStore.load(settings.store_path)


@lru_cache(maxsize=1)
def _answerer() -> Answerer:
    settings = get_settings()
    retriever = Retriever(_store(), settings=settings, llm=LLMClient(settings))
    return Answerer(retriever, settings=settings)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    try:
        n = len(_store())
        return {"status": "ok", "indexed_chunks": n, "version": __version__}
    except FileNotFoundError:
        return {"status": "no_index", "indexed_chunks": 0, "version": __version__}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        answerer = _answerer()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:  # e.g. missing API key
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    result: Answer = answerer.answer(req.question, top_k=req.top_k)
    return AskResponse(
        question=result.question,
        answer=result.text,
        is_grounded=result.is_grounded,
        citations=[CitationOut(**c.__dict__) for c in result.citations],
        retrieved=[
            RetrievedOut(
                source=h.record.source, chunk_index=h.record.chunk_index, score=round(h.score, 4)
            )
            for h in result.retrieved
        ],
        usage=result.usage,
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
