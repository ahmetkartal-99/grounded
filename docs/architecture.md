# Architecture

This document explains how **grounded** turns a folder of documents into
answers that cite their sources, and why it's built the way it is.

## The pipeline

There are two paths through the system: an offline **ingest** path that builds
the index, and an online **ask** path that answers a question against it.

```mermaid
flowchart TD
    subgraph Ingest["Ingest (offline)"]
        A[Documents<br/>.md / .txt] --> B[Chunk<br/>paragraph & sentence aware]
        B --> C[Embed<br/>text-embedding-3-small]
        C --> D[(Vector store<br/>numpy, cosine)]
    end

    subgraph Ask["Ask (online)"]
        Q[Question] --> E[Embed query]
        E --> F[Retrieve top-k<br/>cosine similarity]
        D --> F
        F --> G{Any hits above<br/>min_relevance?}
        G -- no --> H[Abstain<br/>no model call]
        G -- yes --> I[Build grounded prompt<br/>numbered sources]
        I --> J[Generate<br/>gpt-4o-mini, temp 0.1]
        J --> K[Parse inline markers<br/>map to sources]
        K --> L[Answer + citations + usage]
    end
```

## Components

Each module does one thing, and the LLM client is injected throughout so the
whole pipeline runs in tests with a fake — no API key, no network.

| Module | Responsibility |
| --- | --- |
| `config.py` | Typed settings from env / `.env` (Pydantic). One source of truth. |
| `chunking.py` | Split text on paragraph then sentence boundaries, with overlap. Pure stdlib. |
| `llm.py` | Thin OpenAI wrapper: retries with backoff, an injectable client, usage tracking. |
| `store.py` | In-memory vector store backed by numpy; cosine search; save / load to disk. |
| `ingest.py` | Read → chunk → batch-embed → persist. |
| `retriever.py` | Embed the query, search the store, drop anything below the relevance floor. |
| `answer.py` | Build the grounded prompt, call the model, map inline `[n]` markers back to sources. |
| `observability.py` | Token / latency / cost accounting per call and per request. |
| `api.py` | FastAPI service: `POST /ask`, `GET /health`, serves the web UI. |
| `cli.py` | `ingest` / `ask` / `serve`. |

## Key design decisions

**Grounding is a contract, not a hope.** The system prompt instructs the model
to answer *only* from the numbered sources, cite every claim inline, and return
one exact sentence when the context is insufficient. The marker-to-source
mapping in `answer.py` is then verified in code, and `Answer.is_grounded` is
true only if the answer abstained or cited at least one real source. This is
the difference between "an LLM that sounds confident" and "a system you can put
in front of a customer."

**Abstention is first-class.** If retrieval returns nothing above the relevance
floor, the system returns the abstention string *without making a model call* —
faster, cheaper, and impossible to hallucinate. Refusing to answer is a feature.

**A numpy vector store, on purpose.** For a corpus of this size, exact cosine
similarity over a normalized matrix is milliseconds and has zero operational
cost — no extra service to run, nothing for a reviewer to install. The
retrieval interface is deliberately small (`add`, `search`, `save`, `load`), so
swapping in pgvector, FAISS, or a managed vector DB is a contained change behind
a stable boundary rather than a rewrite. Starting simple and leaving an obvious
seam is the right call when you don't yet know the customer's scale.

**Dependency injection over patching.** `LLMClient` wraps a small protocol, and
every component takes its collaborators as constructor arguments. Tests pass a
`FakeLLM` that returns canned embeddings and completions, so the entire pipeline
is exercised deterministically and offline. Nothing reaches for a global.

**Cost and latency are measured, not guessed.** Every model call is recorded
(tokens, estimated cost, wall-clock latency) and surfaced on every answer in the
CLI, the API response, and the web UI. You can't operate — or do capacity
planning for a customer — on numbers you can't see.

## Tradeoffs and limits

These are deliberate scope choices for a focused project, each with a clear path
forward (see the roadmap in the README):

- **Embedding-only retrieval.** No keyword/BM25 component yet, so purely lexical
  matches (an exact error code, a rare SKU) can be missed. Hybrid search is the
  natural next step.
- **No reranking.** Top-k comes straight from cosine similarity; a cross-encoder
  reranker would sharpen precision on harder corpora.
- **In-process index.** The store is loaded per process and rebuilt on demand.
  At larger scale this moves to a dedicated vector service behind the same
  interface.
- **String-match evals.** The eval harness checks required facts and citation
  validity rather than semantic equivalence. An LLM-as-judge pass is the
  intended upgrade, layered on top of the cheap deterministic checks rather than
  replacing them.
