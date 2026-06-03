"""Offline evaluation harness for grounded.

Runs a fixed set of questions through the full pipeline and scores three things
that matter for a trustworthy RAG system:

1. **Accuracy** — does the answer contain the expected fact(s)?
2. **Citation validity** — did it cite a real, expected source?
3. **Abstention** — for questions the documents cannot answer, did it correctly
   refuse instead of hallucinating?

The script prints a per-case table and an aggregate score, and exits non-zero
if the overall pass rate falls below ``--threshold`` so it can gate a release
in CI.

The scoring here uses exact/keyword matching, which is cheap and deterministic.
The natural next step (noted in the README) is to add an LLM-as-judge grader
for answers where wording varies; the scoring functions below are structured so
that grader can slot in without changing the harness.

Usage:
    python evals/run_evals.py --reindex      # rebuild index from the sample corpus
    python evals/run_evals.py                # reuse an existing index
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

# Make the src-layout package importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grounded.answer import ABSTENTION, Answer, Answerer  # noqa: E402
from grounded.config import get_settings  # noqa: E402
from grounded.ingest import ingest  # noqa: E402
from grounded.llm import LLMClient  # noqa: E402
from grounded.retriever import Retriever  # noqa: E402
from grounded.store import VectorStore  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = REPO_ROOT / "data" / "sample_corpus"
DEFAULT_DATASET = REPO_ROOT / "evals" / "dataset.jsonl"


@dataclass
class CaseScore:
    id: str
    passed: bool
    correctness: bool
    citations_ok: bool
    abstention_ok: bool
    preview: str


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def score_case(case: dict, answer: Answer) -> CaseScore:
    """Score one answer against its expected case. Pure and deterministic."""

    should_abstain = case.get("should_abstain", False)
    answered = answer.text.strip() != ABSTENTION

    if should_abstain:
        abstention_ok = not answered                 # correctly refused
        correctness = abstention_ok
        citations_ok = len(answer.citations) == 0    # nothing to cite
    else:
        text_l = answer.text.lower()
        must = [s.lower() for s in case.get("must_include", [])]
        correctness = answered and all(m in text_l for m in must)
        expected = set(case.get("expected_sources", []))
        citations_ok = bool(answer.citations) and (
            not expected or any(c.source in expected for c in answer.citations)
        )
        abstention_ok = answered                      # should NOT have refused

    passed = correctness and citations_ok and abstention_ok
    preview = answer.text.replace("\n", " ")[:70]
    return CaseScore(case["id"], passed, correctness, citations_ok, abstention_ok, preview)


def _print_table(scores: list[CaseScore]) -> None:
    try:
        from rich.console import Console
        from rich.table import Table

        table = Table(title="grounded · evaluation")
        for col in ("case", "result", "accuracy", "citations", "abstention", "answer"):
            table.add_column(col)
        for s in scores:
            mark = "[green]PASS[/green]" if s.passed else "[red]FAIL[/red]"
            table.add_row(
                s.id,
                mark,
                "✓" if s.correctness else "✗",
                "✓" if s.citations_ok else "✗",
                "✓" if s.abstention_ok else "✗",
                s.preview,
            )
        Console().print(table)
    except Exception:  # pragma: no cover - fallback if rich is unavailable
        for s in scores:
            print(f"{'PASS' if s.passed else 'FAIL'}  {s.id}: {s.preview}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate grounded against a dataset.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reindex", action="store_true", help="Rebuild the index first.")
    parser.add_argument("--threshold", type=float, default=0.85, help="Min pass rate to succeed.")
    args = parser.parse_args()

    settings = get_settings()
    llm = LLMClient(settings)

    if args.reindex or not settings.store_path.with_suffix(".json").exists():
        print(f"Indexing corpus at {args.corpus} ...")
        ingest(args.corpus, settings=settings, llm=llm)

    store = VectorStore.load(settings.store_path)
    answerer = Answerer(Retriever(store, settings=settings, llm=llm))

    dataset = load_dataset(args.dataset)
    scores: list[CaseScore] = []
    for case in dataset:
        answer = answerer.answer(case["question"])
        scores.append(score_case(case, answer))

    _print_table(scores)

    passed = sum(s.passed for s in scores)
    total = len(scores)
    pass_rate = passed / total if total else 0.0
    summary = llm.tracker.summary()

    print(f"\nPass rate: {passed}/{total} = {pass_rate:.0%}")
    print(
        f"Cost: ${summary.get('total_cost_usd', 0):.4f} · "
        f"{summary.get('total_tokens', 0)} tokens · "
        f"{summary.get('total_latency_ms', 0):.0f} ms total"
    )

    if pass_rate < args.threshold:
        print(f"\nFAILED: pass rate {pass_rate:.0%} is below threshold {args.threshold:.0%}")
        return 1
    print(f"\nPASSED: pass rate {pass_rate:.0%} meets threshold {args.threshold:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
