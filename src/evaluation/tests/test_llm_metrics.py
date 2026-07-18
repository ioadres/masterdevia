"""RED tests for LLM judge metrics under the new package boundary.

These tests verify that faithfulness_metric, helpfulness_metric, and
ranking_quality_metric are importable from
evaluation.metrics.llm and that the factory
functions return callable metric objects without making real LLM calls.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from evaluation.metrics.llm import (
    faithfulness_metric,
    helpfulness_metric,
    ranking_quality_metric,
)


# ---------------------------------------------------------------------------
# Factory importability and signature
# ---------------------------------------------------------------------------

def test_faithfulness_metric_is_callable() -> None:
    """faithfulness_metric is a callable exported from metrics.llm."""
    assert callable(faithfulness_metric)


def test_helpfulness_metric_is_callable() -> None:
    """helpfulness_metric is a callable exported from metrics.llm."""
    assert callable(helpfulness_metric)


def test_ranking_quality_metric_is_callable() -> None:
    """ranking_quality_metric is a callable exported from metrics.llm."""
    assert callable(ranking_quality_metric)


# ---------------------------------------------------------------------------
# Factory returns metric objects when a stub judge is injected
# ---------------------------------------------------------------------------

def _stub_judge():
    """Return a MagicMock that satisfies DeepEvalBaseLLM duck-type."""
    from deepeval.models import DeepEvalBaseLLM
    judge = MagicMock(spec=DeepEvalBaseLLM)
    judge.get_model_name.return_value = "stub-model"
    return judge


def test_faithfulness_metric_returns_metric_with_injected_judge() -> None:
    """faithfulness_metric(model=stub) returns a metric with the expected threshold."""
    m = faithfulness_metric(model=_stub_judge(), threshold=0.7)
    assert m is not None
    assert m.threshold == pytest.approx(0.7)


def test_helpfulness_metric_returns_metric_with_injected_judge() -> None:
    """helpfulness_metric(model=stub) returns a metric with the expected threshold."""
    m = helpfulness_metric(model=_stub_judge(), threshold=0.6)
    assert m is not None
    assert m.threshold == pytest.approx(0.6)


def test_ranking_quality_metric_returns_metric_with_injected_judge() -> None:
    """ranking_quality_metric(model=stub) returns a metric with the expected threshold."""
    m = ranking_quality_metric(model=_stub_judge(), threshold=0.5)
    assert m is not None
    assert m.threshold == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Metric names are non-empty strings
# ---------------------------------------------------------------------------

def test_faithfulness_metric_has_name() -> None:
    """FaithfulnessMetric exposes a non-empty name."""
    m = faithfulness_metric(model=_stub_judge())
    assert hasattr(m, "__name__") or hasattr(m, "name")
    name = getattr(m, "__name__", None) or getattr(m, "name", "")
    assert isinstance(name, str) and len(name) > 0


def test_helpfulness_metric_name_contains_helpfulness() -> None:
    """helpfulness_metric GEval is named with 'Helpfulness'."""
    m = helpfulness_metric(model=_stub_judge())
    name = getattr(m, "name", "") or getattr(m, "__name__", "")
    assert "Helpfulness" in name or "helpfulness" in name.lower()


def test_ranking_quality_metric_name_contains_ranking() -> None:
    """ranking_quality_metric GEval is named with 'Ranking'."""
    m = ranking_quality_metric(model=_stub_judge())
    name = getattr(m, "name", "") or getattr(m, "__name__", "")
    assert "Ranking" in name or "ranking" in name.lower()
