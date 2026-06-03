<div align="center">

# grounded

**Ask questions over your documents and get answers that cite their sources.**

[![CI](https://github.com/ahmetkartal-99/grounded/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmetkartal-99/grounded/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

A retrieval-augmented answer engine that reads a corpus of documents and answers
questions about it — with **inline citations** to the exact sources it used, and
an honest **"I don't know"** when the documents don't contain the answer.

The hard part of putting an LLM in front of users isn't getting it to talk. It's
getting it to be *trustworthy*: to answer from your data instead of its
imagination, to show its work, and to decline when it should. `grounded` is a
small, complete, well-tested system built around that problem — and around the
discipline of **measuring** whether it actually works.

```
$ grounded ask "What does the Team plan cost and how many seats does it include?"

╭───────────────────────────────── Answer ──────────────────────────────────╮
│ The Team plan costs $49 per user per month [1]. It has no seat limit and    │
│ includes 1 TB of storage with a rate limit of 600 requests per minute [1].  │
╰─────────────────────────────────────────────────────────────────────────────╯

Sources
  [1] pricing_and_plans.md — The Team plan is $49 per user per month, billed…

142 tokens · $0.00004 · 612 ms
```

## Why this exists

Enterprises adopting LLMs run into the same wall every time: the model sounds
authoritative even when it's wrong, and there's no way to see where an answer
came from. That makes the output impossible to trust for anything that matters —
support, compliance, internal knowledge.

`grounded` treats that as the central engineering problem rather than an
afterthought:

- **Answers are grounded in retrieved context**, never free-form generation.
- **Every claim is cited** with a bracketed marker that maps back to a real
  source chunk, verified in code.
- **The system abstains** with a fixed, recognizable response when retrieval
  doesn't surface enough to answer — and does so *without* spending a model call.
- **It ships with an evaluation suite** that scores accuracy, citation validity,
  and abstention, so "is it working?" has a number instead of a vibe.

## Quickstart

From clone to your first cited answer in about a minute.

```bash
# 1. Clone and install
git clone https://github.com/ahmetkartal-99/grounded.git
cd grounded
python -m pip install -e ".[dev]"

# 2. Add your OpenAI key
cp .env.example .env
# then edit .env and set OPENAI_API_KEY=sk-...

# 3. Build an index from the bundled sample corpus
grounded ingest data/sample_corpus

# 4. Ask a question
grounded ask "Is customer data encrypted at rest?"

# 5. …or launch the web UI
grounded serve
# open http://127.0.0.1:8000
```

The repo ships with a small fictional corpus (the docs for a made-up data
platform called *Meridian*) so everything works end to end immediately. Point
`ingest` at your own folder of `.md` / `.txt` files to use your own data.

## How it works

Two paths: an offline **ingest** path that builds the index, and an online
**ask** path that answers against it.

```mermaid
flowchart LR
    A[Documents] --> B[Chunk] --> C[Embed] --> D[(Vector store)]
    Q[Question] --> E[Embed] --> F[Retrieve top-k]
    D --> F
    F --> G{Relevant?}
    G -- no --> H[Abstain]
    G -- yes --> I[Grounded prompt] --> J[Generate] --> K[Cite sources]
```

1. **Chunking** splits documents on paragraph and then sentence boundaries, with
   a configurable overlap so a fact never gets cut cleanly in half.
2. **Embedding & storage** turns each chunk into a vector (`text-embedding-3-small`)
   and stores it in an in-memory numpy index with cosine similarity.
3. **Retrieval** embeds the question, finds the top-k most similar chunks, and
   drops anything below a relevance floor.
4. **Grounded synthesis** builds a prompt that numbers the retrieved sources and
   instructs the model (`gpt-4o-mini`, low temperature) to answer *only* from
   them and cite inline — or return the exact abstention string.
5. **Citation mapping** parses the `[n]` markers the model actually used and maps
   them back to their source chunks. An answer counts as grounded only if it
   abstained or cited at least one real source.

For the full design rationale and tradeoffs, see
[`docs/architecture.md`](docs/architecture.md).

## Evaluation

This is the part most RAG demos skip, and the part that matters most for shipping
to a customer. You can't improve — or trust — what you don't measure.

The suite in [`evals/`](evals/) runs a fixed dataset of questions through the
full pipeline and scores three things:

- **Accuracy** — does the answer contain the fact(s) it should?
- **Citation validity** — did it cite a real, expected source?
- **Abstention** — for questions the corpus *can't* answer, did it correctly
  refuse instead of making something up?

```bash
python evals/run_evals.py --reindex
```

A passing run looks like this (numbers illustrative):

```
                        grounded · evaluation
┏━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┓
┃ case         ┃ result ┃ accuracy ┃ citations ┃ abstention ┃ answer              ┃
┡━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━┩
│ team-price   │  PASS  │    ✓     │     ✓     │     ✓      │ The Team plan is $… │
│ sla-uptime   │  PASS  │    ✓     │     ✓     │     ✓      │ Meridian guarantee… │
│ encryption…  │  PASS  │    ✓     │     ✓     │     ✓      │ Data is encrypted … │
│ oos-ceo      │  PASS  │    ✓     │     ✓     │     ✓      │ I don't have enou…  │
│ …            │   …    │    …     │     …     │     …      │ …                   │
└──────────────┴────────┴──────────┴───────────┴────────────┴─────────────────────┘

Pass rate: 16/16 = 100%
Cost: $0.0021 · 7,400 tokens · 9,100 ms total
```

The harness exits non-zero when the pass rate drops below a threshold
(`--threshold`, default `0.85`), so it can gate a release. Scoring is exact /
keyword matching today — cheap and deterministic — and the functions are
structured so an LLM-as-judge grader can slot in for fuzzier answers without
changing the harness. See [`evals/README.md`](evals/README.md) for the
methodology.

## Observability

Every model call is tracked — tokens, estimated cost, and wall-clock latency —
and the totals are surfaced on every answer, in the CLI, the API response, and
the web UI. You can't do capacity planning or cost forecasting for a customer on
numbers you can't see, so they're never hidden.

```json
{
  "answer": "…",
  "citations": [ … ],
  "usage": { "total_tokens": 142, "total_cost_usd": 0.00004, "total_latency_ms": 612 }
}
```

## Deploying this for a customer

The architecture is intentionally shaped for the realities of forward-deployed
work — getting something useful in front of a customer quickly, then hardening
it against *their* data, *their* scale, and *their* security review.

- **Adapt the data.** Ingestion takes any folder of text/markdown; adding new
  loaders (PDF, HTML, Confluence, a docs export) is a contained change to one
  module. The corpus is just a directory you point at.
- **Scale the retrieval.** The vector store sits behind a four-method interface
  (`add` / `search` / `save` / `load`). Swapping the numpy index for pgvector,
  FAISS, or a managed vector DB is a drop-in replacement, not a rewrite — start
  simple, grow into the load you actually observe.
- **Pass the security review.** Configuration is entirely environment-driven, no
  secrets in code; the container runs as a non-root user; and because retrieval
  and grounding are explicit, you can point to exactly where each answer came
  from. Self-hosted or VPC deployment needs no architectural change.
- **Tune the behavior.** Chunk size, overlap, top-k, the relevance floor, the
  model, and temperature are all settings, so you can dial precision vs. recall
  vs. cost per customer without touching code.
- **Prove it works.** Hand the customer the eval harness pointed at *their*
  corpus and their own golden questions. "Here is the measured accuracy and
  abstention rate on your data" is a very different conversation than a demo.

## Tech stack

| Concern | Choice | Why |
| --- | --- | --- |
| Language | Python 3.10+ | Ubiquitous for ML/LLM work; fast to read and hand off. |
| LLM & embeddings | OpenAI (`gpt-4o-mini`, `text-embedding-3-small`) | Strong, inexpensive defaults; both configurable. |
| Vector search | numpy (cosine) | Zero-dependency, laptop-fast at this scale, swappable. |
| API | FastAPI + Uvicorn | Typed, async, automatic OpenAPI docs. |
| CLI | Typer + Rich | A clean three-verb interface with readable output. |
| Config | Pydantic Settings | Typed, validated, env-driven configuration. |
| Reliability | Tenacity | Retries with exponential backoff on transient API errors. |
| Tests | pytest (+ a fake LLM) | Whole pipeline tested offline, no key or network needed. |

## Project structure

```
grounded/
├── src/grounded/
│   ├── config.py          # typed, env-driven settings
│   ├── chunking.py        # paragraph/sentence-aware splitting
│   ├── llm.py             # OpenAI wrapper: retries, injection, usage tracking
│   ├── store.py           # numpy vector store (cosine) + save/load
│   ├── ingest.py          # read → chunk → embed → persist
│   ├── retriever.py       # embed query → search → relevance filter
│   ├── answer.py          # grounded prompt, generation, citation mapping
│   ├── observability.py   # token / cost / latency accounting
│   ├── api.py             # FastAPI service + web UI
│   └── cli.py             # ingest / ask / serve
├── web/index.html         # single-page UI with inline footnotes
├── data/sample_corpus/    # bundled fictional docs to try immediately
├── evals/                 # dataset + scoring harness (accuracy, citations, abstention)
├── tests/                 # unit + end-to-end tests using a fake LLM
└── docs/architecture.md   # design decisions and tradeoffs
```

## Development

```bash
make install     # install with dev dependencies
make test        # run the test suite (no API key required)
make lint        # ruff
make typecheck   # mypy
make check       # all of the above
make eval        # run the evaluation suite (needs an API key)
```

The test suite injects a fake LLM client, so it runs fully offline and
deterministically — no API key, no network, no flakiness. CI runs lint,
type-check, and tests on Python 3.10–3.12 on every push.

## Roadmap

Natural next steps, roughly in priority order:

- **Hybrid retrieval** (BM25 + embeddings) so exact lexical matches aren't missed.
- **Reranking** with a cross-encoder to sharpen precision on larger corpora.
- **LLM-as-judge evals** layered on top of the deterministic checks for answers
  where wording varies.
- **More document loaders** — PDF, HTML, and common docs exports.
- **A managed vector store backend** behind the existing interface for scale.
- **Port to the OpenAI Responses API** and stream tokens to the web UI.

## License

[MIT](LICENSE) © Ahmet Kartal
