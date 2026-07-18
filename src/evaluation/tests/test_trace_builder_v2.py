"""Tests for the new trace_builder shape (queries/search/rerank/bonus).

Verifies:
1. Import from evaluation.runners.trace_builder
2. build_trace() output matches the new 4-phase pipeline structure
3. build_trace() does NOT contain 'category' in the meta section
"""
from __future__ import annotations

from typing import Any


# ── Import boundary ────────────────────────────────────────────────────────────

def test_trace_builder_importable():
    from evaluation.runners.trace_builder import build_trace  # noqa: F401


def test_extract_functions_importable():
    from evaluation.runners.trace_builder import (  # noqa: F401
        extract_queries,
        extract_search,
        extract_rerank,
        extract_bonus,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_golden(input_text: str = "busco dev", metadata: dict | None = None):
    from deepeval.dataset import Golden
    return Golden(input=input_text, additional_metadata=metadata or {"id": "q1"})


# ── build_trace has no category ───────────────────────────────────────────────

def test_build_trace_no_category():
    from evaluation.runners.trace_builder import build_trace

    golden = _make_golden(metadata={"id": "q1", "category": "standard"})
    state: dict[str, Any] = {}
    trace = build_trace(golden, state, elapsed_seconds=0.1)
    assert "category" not in trace["meta"], (
        f"build_trace meta must NOT contain 'category'. Got keys: {list(trace['meta'])}"
    )


def test_build_trace_no_category_even_when_golden_has_it():
    """Even when golden additional_metadata includes category, trace must omit it."""
    from evaluation.runners.trace_builder import build_trace

    golden = _make_golden(metadata={"id": "q2", "category": "hard", "expected_skills": ["Python"]})
    trace = build_trace(golden, {}, elapsed_seconds=0.2)
    assert "category" not in trace["meta"]


def test_build_trace_meta_expected_keys():
    from evaluation.runners.trace_builder import build_trace

    golden = _make_golden(metadata={"id": "q3", "expected_skills": ["Go"]})
    trace = build_trace(golden, {}, elapsed_seconds=0.5)

    meta = trace["meta"]
    assert "query_id" in meta
    assert "query" in meta
    assert "elapsed_seconds" in meta
    assert "error" in meta
    assert "timestamp" in meta
    assert "category" not in meta


def test_build_trace_returns_required_sections():
    from evaluation.runners.trace_builder import build_trace

    golden = _make_golden()
    trace = build_trace(golden, {}, elapsed_seconds=0.1)

    assert "meta" in trace
    assert "queries" in trace
    assert "search" in trace
    assert "rerank" in trace
    assert "bonus" in trace
    # Old sections must be gone
    assert "state" not in trace
    assert "matching" not in trace
    assert "comparison" not in trace


def test_build_trace_with_error():
    from evaluation.runners.trace_builder import build_trace

    golden = _make_golden(metadata={"id": "q4"})
    trace = build_trace(golden, {}, elapsed_seconds=0.05, error="TimeoutError: timed out")
    assert trace["meta"]["error"] == "TimeoutError: timed out"
    assert "category" not in trace["meta"]


def test_build_trace_queries_section():
    from evaluation.runners.trace_builder import build_trace

    golden = _make_golden(metadata={"id": "q5"})
    state = {
        "precise_query": "Python senior backend",
        "semantic_query": "experienced engineer async",
        "bonus_query": "open source contributor",
    }
    trace = build_trace(golden, state, elapsed_seconds=0.1)
    q = trace["queries"]
    assert q["precise_query"] == "Python senior backend"
    assert q["semantic_query"] == "experienced engineer async"
    assert q["bonus_query"] == "open source contributor"


def test_build_trace_search_section_structure():
    from evaluation.runners.trace_builder import build_trace

    golden = _make_golden(metadata={"id": "q6"})
    state = {
        "search_precise":  {"candidates": [{"id": "c1", "score": 0.9, "skills": ["Python"], "location": "BA", "cv": "long text"}], "query_used": "Python senior", "total_found": 1},
        "search_semantic": {"candidates": [{"id": "c2", "score": 0.7, "skills": ["Go"],     "location": "MX", "cv": "another cv"}], "query_used": "async engineer",  "total_found": 1},
        "search_total_found": 2,
    }
    trace = build_trace(golden, state, elapsed_seconds=0.2)
    s = trace["search"]
    assert "precise" in s
    assert "semantic" in s
    assert s["total_retrieved"] == 2
    # cv must be stripped
    assert "cv" not in s["precise"]["candidates"][0]
    assert "cv" not in s["semantic"]["candidates"][0]
    assert s["precise"]["candidates"][0]["id"] == "c1"
    assert s["semantic"]["candidates"][0]["id"] == "c2"


def test_build_trace_rerank_section():
    from evaluation.runners.trace_builder import build_trace

    golden = _make_golden(metadata={"id": "q7"})
    state = {
        "reranked_candidates": [{"id": "c1", "score": 0.95, "skills": ["Python"], "location": "BA"}],
        "reranked_total": 1,
    }
    trace = build_trace(golden, state, elapsed_seconds=0.1)
    r = trace["rerank"]
    assert r["total"] == 1
    assert r["candidates"][0]["id"] == "c1"


def test_build_trace_bonus_section():
    from evaluation.runners.trace_builder import build_trace

    golden = _make_golden(metadata={"id": "q8"})
    state = {
        "best_candidates": [
            {"id": "c1", "score": 1.1, "skills": ["Python"], "location": "BA"},
            {"id": "c2", "score": 0.9, "skills": ["Go"],     "location": "MX"},
        ],
        "best_candidates_total": 2,
        "bonus_audit": {"tie_zone": True},
    }
    trace = build_trace(golden, state, elapsed_seconds=0.1)
    b = trace["bonus"]
    assert b["total"] == 2
    assert b["final_ranking"][0]["rank"] == 1
    assert b["final_ranking"][1]["rank"] == 2
    assert b["audit"]["tie_zone"] is True
