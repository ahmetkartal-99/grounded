"""Lightweight observability for model calls.

Every LLM and embedding call flows through here so we always know three
things a customer will ask about on day one: how much did it cost, how slow
was it, and how many tokens did it burn. Keeping this in one place means we
can later ship the same numbers to Datadog/OTel without touching call sites.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock

logger = logging.getLogger("grounded.observability")

# Illustrative USD prices per 1M tokens. These change over time — treat them
# as a starting point and confirm current pricing for production reporting.
# Source of truth in a real deployment: your billing/config service.
PRICING_USD_PER_1M = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
    "text-embedding-3-large": {"input": 0.13, "output": 0.0},
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate the USD cost of a call. Returns 0.0 for unknown models."""

    rates = PRICING_USD_PER_1M.get(model)
    if not rates:
        logger.debug("No pricing entry for model %s; reporting $0.00", model)
        return 0.0
    return (
        input_tokens / 1_000_000 * rates["input"]
        + output_tokens / 1_000_000 * rates["output"]
    )


@dataclass
class CallRecord:
    """A single model call's telemetry."""

    operation: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0


@dataclass
class UsageTracker:
    """Accumulates telemetry across calls. Thread-safe."""

    records: list[CallRecord] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def record(self, record: CallRecord) -> None:
        with self._lock:
            self.records.append(record)
        logger.info(
            "%s model=%s tokens=%d/%d latency=%.0fms cost=$%.5f",
            record.operation,
            record.model,
            record.input_tokens,
            record.output_tokens,
            record.latency_ms,
            record.cost_usd,
        )

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(r.input_tokens + r.output_tokens for r in self.records)

    def summary(self) -> dict[str, float | int]:
        return {
            "calls": len(self.records),
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_latency_ms": round(sum(r.latency_ms for r in self.records), 1),
        }


@contextmanager
def timed() -> Iterator[_Timer]:
    """Context manager that measures wall-clock latency in milliseconds."""

    timer = _Timer()
    start = time.perf_counter()
    try:
        yield timer
    finally:
        timer.latency_ms = (time.perf_counter() - start) * 1000.0


@dataclass
class _Timer:
    latency_ms: float = 0.0
