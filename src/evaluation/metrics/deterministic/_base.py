"""Base class for deterministic (non-LLM) metrics over a TalentScout trace.

DeepEval metrics implement a 5-part contract: ``measure`` / ``a_measure`` set
``self.score`` + ``self.success``; ``is_successful`` reports pass/fail against
``self.threshold``; ``__name__`` labels the metric. (Same contract DeepEval's own
ROUGE example uses for a non-LLM metric.)

``TraceMetric`` factors the shared plumbing: it unwraps the trace from the test
case's metadata and delegates the actual scoring to ``_evaluate(trace)``. Each
concrete metric writes only its pure set-comparison logic -- no LLM, fully
deterministic and reproducible.
"""

from __future__ import annotations

from typing import Any

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from evaluation._internal.test_cases import TRACE_METADATA_KEY


def _is_evaluable(trace: dict) -> bool:
    """Return True if the trace produced evaluable output.

    A trace is NOT evaluable when:
    - It has a top-level ``error`` field with a truthy value (runtime crash).
    - ``bonus.final_ranking`` is missing or empty (pipeline did not produce output).
    - Both ``search.precise`` and ``search.semantic`` are empty (no retrieval happened).

    Quality metrics must call this at the top of ``_evaluate`` and return N/A
    (score=None) when the trace is not evaluable. This separates *run health*
    (did the pipeline execute?) from *quality* (was the output good?).

    Note: search branches can be either a list (simple shape) or a dict with a
    ``candidates`` key (pipeline shape). Both are handled gracefully.
    """
    if trace.get("error"):
        return False
    final_ranking = (trace.get("bonus") or {}).get("final_ranking") or []
    if not final_ranking:
        return False

    def _has_candidates(branch) -> bool:
        if isinstance(branch, dict):
            return bool(branch.get("candidates"))
        return bool(branch)

    search = trace.get("search") or {}
    return _has_candidates(search.get("precise")) or _has_candidates(search.get("semantic"))


class TraceMetric(BaseMetric):
    """A metric whose signal comes from the structured trace, not an LLM."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.score = 0.0
        self.success = False
        self.reason: str | None = None
        self.error: str | None = None
        # Deterministic: force the sync path and report zero LLM cost.
        self.async_mode = False
        self.evaluation_cost = 0.0

    def measure(self, test_case: LLMTestCase) -> float:
        trace = (test_case.metadata or {}).get(TRACE_METADATA_KEY)
        if trace is None:
            raise ValueError(
                f"{self.__name__} needs the trace under "
                f"metadata['{TRACE_METADATA_KEY}']; "
                "build the test case with trace_to_test_case()."
            )
        result = self._evaluate(trace)
        # _evaluate may return (None, reason) to signal N/A (not-evaluable trace).
        if result[0] is None:
            self.score = None
            self.success = None
            self.reason = result[1]
            return None
        self.score, self.reason = result
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success

    def _evaluate(self, trace: dict[str, Any]) -> tuple[float, str]:
        """Return ``(score, reason)`` for the given trace. Override me."""
        raise NotImplementedError
