"""RED tests for evaluation package boundary.

These tests verify that the public surface of the new package is correctly
importable and exposes the expected names. They fail until the package and
its sub-modules are created.
"""
from __future__ import annotations

import importlib

import pytest


# ---------------------------------------------------------------------------
# Test 1: Top-level package is importable
# ---------------------------------------------------------------------------

def test_candidate_offer_matching_package_is_importable() -> None:
    """evaluation must be importable as a package."""
    pkg = importlib.import_module("evaluation")
    assert pkg is not None


# ---------------------------------------------------------------------------
# Test 2: field.schema exports FieldTrace
# ---------------------------------------------------------------------------

def test_field_schema_exports_field_trace() -> None:
    """evaluation.field.schema exports FieldTrace."""
    mod = importlib.import_module("evaluation.field.schema")
    assert hasattr(mod, "FieldTrace"), "FieldTrace not found in field.schema"
    assert callable(mod.FieldTrace)


def test_field_schema_exports_field_candidate() -> None:
    """field.schema also exports FieldCandidate."""
    mod = importlib.import_module("evaluation.field.schema")
    assert hasattr(mod, "FieldCandidate")


def test_field_schema_exports_field_ranking_entry() -> None:
    """field.schema also exports FieldRankingEntry."""
    mod = importlib.import_module("evaluation.field.schema")
    assert hasattr(mod, "FieldRankingEntry")


def test_field_schema_exports_field_run_metadata() -> None:
    """field.schema also exports FieldRunMetadata."""
    mod = importlib.import_module("evaluation.field.schema")
    assert hasattr(mod, "FieldRunMetadata")


# ---------------------------------------------------------------------------
# Test 3: field.parse_trace exports parse_trace callable
# ---------------------------------------------------------------------------

def test_parse_trace_module_exports_parse_trace() -> None:
    """evaluation.field.parse_trace exports parse_trace."""
    mod = importlib.import_module(
        "evaluation.field.parse_trace"
    )
    assert hasattr(mod, "parse_trace"), "parse_trace not found in field.parse_trace"
    assert callable(mod.parse_trace)


def test_parse_trace_is_callable_and_accepts_dict() -> None:
    """parse_trace accepts a dict and returns a FieldTrace-like object."""
    from evaluation.field.parse_trace import parse_trace
    from evaluation.field.schema import FieldTrace

    result = parse_trace({
        "meta": {"testId": "boundary-test", "timestamp": "2026-01-01"},
        "request": {"query": "boundary"},
        "response": {"candidates": [], "ranking": []},
    })
    assert isinstance(result, FieldTrace)
    assert result.meta.run_id == "boundary-test"


# ---------------------------------------------------------------------------
# Task 6.1 — Legacy path guard and new datasets location
# ---------------------------------------------------------------------------

def test_new_datasets_path_has_eval_queries_golden() -> None:
    """evaluation.datasets/goldens/eval_queries.json must exist."""
    from pathlib import Path
    import importlib

    pkg = importlib.import_module("evaluation")
    pkg_dir = Path(pkg.__file__).resolve().parent
    golden = pkg_dir / "datasets" / "goldens" / "eval_queries.json"
    assert golden.exists(), (
        f"Golden dataset not found at {golden}. "
        "Datasets must live under evaluation/datasets/goldens/"
    )


def test_new_datasets_path_has_smoke_golden() -> None:
    """evaluation.datasets/goldens/smoke.json must exist."""
    from pathlib import Path
    import importlib

    pkg = importlib.import_module("evaluation")
    pkg_dir = Path(pkg.__file__).resolve().parent
    golden = pkg_dir / "datasets" / "goldens" / "smoke.json"
    assert golden.exists(), (
        f"Smoke dataset not found at {golden}. "
        "Datasets must live under evaluation/datasets/goldens/"
    )


def test_canonical_metrics_import_is_from_candidate_offer_matching() -> None:
    """The canonical metrics import path is the new package, not the legacy evaluation.metrics."""
    # All current deterministic metrics must be importable from the canonical path.
    from evaluation.metrics.deterministic import (
        NoForbiddenTermsInOutput,
        OnlyRanksRetrievedCandidates,
        RankingPrioritizesTaggedCandidates,
        RetrievalReachesTaggedCandidates,
    )
    assert OnlyRanksRetrievedCandidates is not None
    assert RetrievalReachesTaggedCandidates is not None
    assert RankingPrioritizesTaggedCandidates is not None
    assert NoForbiddenTermsInOutput is not None


def test_canonical_trace_store_import_is_from_internal() -> None:
    """The canonical trace_store import path is _internal, not legacy evaluation.runners."""
    from evaluation._internal.trace_store import load_traces
    assert callable(load_traces)
