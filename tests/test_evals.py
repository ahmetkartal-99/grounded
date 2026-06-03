"""Tests for the eval harness scoring logic.

We import the eval script by path (it lives outside the package) and exercise
``score_case`` with synthetic answers, so the scoring rules themselves are
covered by CI.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from grounded.answer import ABSTENTION, Answer, Citation

_EVALS = Path(__file__).resolve().parents[1] / "evals" / "run_evals.py"
_spec = importlib.util.spec_from_file_location("run_evals", _EVALS)
run_evals = importlib.util.module_from_spec(_spec)
sys.modules["run_evals"] = run_evals
_spec.loader.exec_module(run_evals)


def _answer(text: str, citations=None) -> Answer:
    return Answer(question="q", text=text, citations=citations or [])


def _case(must, sources):
    return {
        "id": "x",
        "must_include": must,
        "expected_sources": sources,
        "should_abstain": False,
    }


def test_answerable_case_passes_when_fact_and_citation_present():
    case = _case(["99.9%"], ["sla.md"])
    ans = _answer("It is 99.9%. [1]", [Citation(1, "sla.md", 0, "...")])
    score = run_evals.score_case(case, ans)
    assert score.passed and score.correctness and score.citations_ok


def test_answerable_case_fails_when_fact_missing():
    case = _case(["99.9%"], ["sla.md"])
    ans = _answer("It is 95%. [1]", [Citation(1, "sla.md", 0, "...")])
    score = run_evals.score_case(case, ans)
    assert not score.correctness and not score.passed


def test_answerable_case_fails_on_wrong_source():
    case = _case(["99.9%"], ["sla.md"])
    ans = _answer("It is 99.9%. [1]", [Citation(1, "pricing.md", 0, "...")])
    score = run_evals.score_case(case, ans)
    assert not score.citations_ok and not score.passed


def test_abstention_case_passes_when_model_refuses():
    case = {"id": "oos", "must_include": [], "expected_sources": [], "should_abstain": True}
    score = run_evals.score_case(case, _answer(ABSTENTION))
    assert score.passed and score.abstention_ok


def test_abstention_case_fails_when_model_hallucinates():
    case = {"id": "oos", "must_include": [], "expected_sources": [], "should_abstain": True}
    ans = _answer("The CEO is Jane Doe. [1]", [Citation(1, "x.md", 0, "...")])
    score = run_evals.score_case(case, ans)
    assert not score.abstention_ok and not score.passed
