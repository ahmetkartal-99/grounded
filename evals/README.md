# Evaluation

A RAG system is only as trustworthy as the evidence that it behaves well. This
folder is that evidence: a fixed dataset and a harness that scores the pipeline
end to end, so a change that quietly makes answers worse fails the build instead
of shipping.

## What we measure

Each case in [`dataset.jsonl`](./dataset.jsonl) is scored on three axes:

| Axis | Question it answers | How it's scored |
| --- | --- | --- |
| **Accuracy** | Did the answer contain the expected fact? | Keyword match against `must_include` |
| **Citation validity** | Did it cite a real, expected source? | Cited source ∈ `expected_sources` |
| **Abstention** | Did it refuse when the docs can't answer? | Exact match to the abstention string |

A case passes only if **all three** hold. Abstention cases (`should_abstain:
true`) are the ones that catch hallucination: the documents contain no CEO name
or stock ticker, so the correct behaviour is to decline.

## Why keyword + exact matching

It's deterministic, free, and fast — the harness can run on every commit with no
flakiness. The known limitation is that it can't grade a correct answer that's
phrased unexpectedly. The structured `score_case` function is written so an
**LLM-as-judge** grader can be added for those cases without touching the rest
of the harness (see the roadmap in the top-level README).

## Running it

```bash
# rebuild the index from the sample corpus, then evaluate
python evals/run_evals.py --reindex

# reuse an existing index
python evals/run_evals.py

# require a higher bar (exits non-zero below the threshold)
python evals/run_evals.py --threshold 0.9
```

The harness prints a per-case table plus the aggregate pass rate and the total
token cost and latency of the run, then exits non-zero if the pass rate is below
`--threshold`. That exit code is what lets CI gate a release on answer quality.

## Extending the dataset

Add a line to `dataset.jsonl`:

```json
{"id": "my-case", "question": "...", "must_include": ["fact"], "expected_sources": ["doc.md"], "should_abstain": false}
```

Treat the dataset as a living asset: every time the system gets an answer wrong
in the wild, add the case here so it can never regress silently again.
