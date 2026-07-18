"""Tests for _internal/test_cases.py — trace → LLMTestCase adapter.

These tests drive:
  - trace_to_test_case returns a DeepEval LLMTestCase
  - the test case has input, actual_output, retrieval_context, metadata
  - metadata carries the full trace under TRACE_METADATA_KEY
  - retrieval_context is built from search.precise + search.semantic candidates

Import under test:
    from evaluation._internal.test_cases import trace_to_test_case
"""

from __future__ import annotations

import pytest
from deepeval.test_case import LLMTestCase

from evaluation._internal.test_cases import (
    TRACE_METADATA_KEY,
    trace_to_test_case,
)

# ---------------------------------------------------------------------------
# Minimal valid trace fixture (new shape)
# ---------------------------------------------------------------------------

_MINIMAL_TRACE: dict = {
    "meta": {
        "query": "senior Python backend engineer",
        "error": None,
    },
    "queries": {
        "precise_query": "Python senior backend",
        "semantic_query": "async engineer experience",
        "bonus_query": "open source",
    },
    "search": {
        "precise": {
            "candidates": [
                {
                    "id": "c_001",
                    "score": 0.92,
                    "skills": ["Python", "Django", "FastAPI"],
                    "location": "Madrid",
                },
            ],
            "query_used": "Python senior backend",
            "total_found": 1,
        },
        "semantic": {
            "candidates": [
                {
                    "id": "c_002",
                    "score": 0.75,
                    "skills": ["Python", "Flask"],
                    "location": "Barcelona",
                },
            ],
            "query_used": "async engineer experience",
            "total_found": 1,
        },
        "total_retrieved": 2,
    },
    "rerank": {
        "candidates": [
            {"id": "c_001", "score": 0.95, "skills": ["Python", "Django", "FastAPI"], "location": "Madrid"},
            {"id": "c_002", "score": 0.72, "skills": ["Python", "Flask"],             "location": "Barcelona"},
        ],
        "total": 2,
    },
    "bonus": {
        "final_ranking": [
            {"id": "c_001", "rank": 1, "score": 1.05, "skills": ["Python", "Django", "FastAPI"], "location": "Madrid"},
            {"id": "c_002", "rank": 2, "score": 0.72, "skills": ["Python", "Flask"],             "location": "Barcelona"},
        ],
        "total": 2,
        "audit": {},
    },
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_trace_to_test_case_returns_llm_test_case():
    """trace_to_test_case must return a DeepEval LLMTestCase."""
    result = trace_to_test_case(_MINIMAL_TRACE)
    assert isinstance(result, LLMTestCase)


def test_trace_to_test_case_input_is_query():
    """The test case input is the query from trace.meta.query."""
    result = trace_to_test_case(_MINIMAL_TRACE)
    assert result.input == "senior Python backend engineer"


def test_trace_to_test_case_has_actual_output():
    """actual_output is a non-empty string (the rendered presentation)."""
    result = trace_to_test_case(_MINIMAL_TRACE)
    assert isinstance(result.actual_output, str)
    assert len(result.actual_output) > 0


def test_trace_to_test_case_retrieval_context_is_list():
    """retrieval_context is a list of strings (one per unique candidate)."""
    result = trace_to_test_case(_MINIMAL_TRACE)
    assert isinstance(result.retrieval_context, list)
    assert all(isinstance(s, str) for s in result.retrieval_context)


def test_trace_to_test_case_retrieval_context_has_candidate_ids():
    """Both candidates appear in retrieval_context."""
    result = trace_to_test_case(_MINIMAL_TRACE)
    combined = " ".join(result.retrieval_context)
    assert "c_001" in combined
    assert "c_002" in combined


def test_trace_to_test_case_retrieval_context_has_skills():
    """Skills appear in retrieval_context entries."""
    result = trace_to_test_case(_MINIMAL_TRACE)
    combined = " ".join(result.retrieval_context)
    assert "Python" in combined


def test_trace_to_test_case_retrieval_context_deduplicates():
    """Candidates appearing in both precise and semantic are listed only once."""
    trace = {
        "meta": {"query": "q", "error": None},
        "queries": {"precise_query": "", "semantic_query": "", "bonus_query": ""},
        "search": {
            "precise":  {"candidates": [{"id": "shared", "score": 0.9, "skills": [], "location": ""}], "query_used": "", "total_found": 1},
            "semantic": {"candidates": [{"id": "shared", "score": 0.8, "skills": [], "location": ""}], "query_used": "", "total_found": 1},
            "total_retrieved": 1,
        },
        "rerank": {"candidates": [], "total": 0},
        "bonus":  {"final_ranking": [], "total": 0, "audit": {}},
    }
    result = trace_to_test_case(trace)
    assert result.retrieval_context.count(
        next(s for s in result.retrieval_context if "shared" in s)
    ) == 1


def test_trace_to_test_case_metadata_contains_trace():
    """The full trace is stashed under metadata[TRACE_METADATA_KEY]."""
    result = trace_to_test_case(_MINIMAL_TRACE)
    assert result.metadata is not None
    assert TRACE_METADATA_KEY in result.metadata
    assert result.metadata[TRACE_METADATA_KEY] is _MINIMAL_TRACE
