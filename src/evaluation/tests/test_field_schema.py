"""RED tests for FieldTrace parsing and parse_trace().

These tests describe the contract for the field/schema.py models and the
parse_trace() normalization function before the implementation exists.
Each test calls real production code and asserts a specific expected value.
"""
from __future__ import annotations

import pytest

from evaluation.field.schema import (
    FieldCandidate,
    FieldRankingEntry,
    FieldRunMetadata,
    FieldTrace,
)
from evaluation.field.parse_trace import parse_trace


# ---------------------------------------------------------------------------
# Test 1: FieldTrace accepts a fully-populated dict of known-good values
# ---------------------------------------------------------------------------

def test_field_trace_parses_minimal_valid_dict() -> None:
    """FieldTrace constructs from a minimal set of fields without error."""
    trace = FieldTrace(
        meta=FieldRunMetadata(run_id="run-1", timestamp="2026-01-01T00:00:00"),
        query="Python developer",
        retrieved_candidates=[],
        ranking=[],
    )
    assert trace.meta.run_id == "run-1"
    assert trace.query == "Python developer"
    assert trace.retrieved_candidates == []
    assert trace.ranking == []


def test_field_trace_stores_raw_passthrough() -> None:
    """FieldTrace.raw defaults to empty dict and accepts arbitrary data."""
    trace = FieldTrace(
        meta=FieldRunMetadata(run_id="x", timestamp=""),
        query="q",
        retrieved_candidates=[],
        ranking=[],
        raw={"custom_key": 42},
    )
    assert trace.raw["custom_key"] == 42


# ---------------------------------------------------------------------------
# Test 2: parse_trace() maps meta.testId → FieldTrace.meta.run_id
# ---------------------------------------------------------------------------

def test_parse_trace_uses_test_id_as_run_id() -> None:
    """When only testId is present in meta, it becomes FieldTrace.meta.run_id."""
    raw = {
        "meta": {"testId": "test-abc-123", "timestamp": "2026-06-01T00:00:00"},
        "request": {"query": "any query"},
        "response": {"candidates": [], "ranking": []},
    }
    result = parse_trace(raw)
    assert result.meta.run_id == "test-abc-123"


def test_parse_trace_prefers_run_id_over_test_id() -> None:
    """When both runId and testId exist, runId wins."""
    raw = {
        "meta": {
            "runId": "run-preferred",
            "testId": "test-fallback",
            "timestamp": "2026-06-01T00:00:00",
        },
        "request": {"query": "q"},
        "response": {"candidates": [], "ranking": []},
    }
    result = parse_trace(raw)
    assert result.meta.run_id == "run-preferred"


# ---------------------------------------------------------------------------
# Test 3: parse_trace() maps request.query → FieldTrace.query
# ---------------------------------------------------------------------------

def test_parse_trace_maps_query() -> None:
    """request.query becomes FieldTrace.query."""
    raw = {
        "meta": {"testId": "t1", "timestamp": ""},
        "request": {"query": "senior React engineer"},
        "response": {"candidates": [], "ranking": []},
    }
    result = parse_trace(raw)
    assert result.query == "senior React engineer"


def test_parse_trace_query_empty_when_missing() -> None:
    """When request.query is absent, FieldTrace.query is empty string."""
    raw = {
        "meta": {"testId": "t2", "timestamp": ""},
        "request": {},
        "response": {"candidates": [], "ranking": []},
    }
    result = parse_trace(raw)
    assert result.query == ""


# ---------------------------------------------------------------------------
# Test 4: parse_trace() maps response.candidates → retrieved_candidates
# ---------------------------------------------------------------------------

def test_parse_trace_maps_candidates() -> None:
    """response.candidates becomes retrieved_candidates with correct fields."""
    raw = {
        "meta": {"testId": "t3", "timestamp": ""},
        "request": {"query": "q"},
        "response": {
            "candidates": [
                {"id": "c1", "name": "Alice", "score": 0.9},
                {"id": "c2", "name": "Bob", "score": 0.7},
            ],
            "ranking": [],
        },
    }
    result = parse_trace(raw)
    assert len(result.retrieved_candidates) == 2
    assert result.retrieved_candidates[0].id == "c1"
    assert result.retrieved_candidates[0].name == "Alice"
    assert result.retrieved_candidates[0].score == pytest.approx(0.9)
    assert result.retrieved_candidates[1].id == "c2"


def test_parse_trace_candidates_id_coerced_to_str() -> None:
    """Candidate ids are coerced to str even when given as integers."""
    raw = {
        "meta": {"testId": "t4", "timestamp": ""},
        "request": {"query": "q"},
        "response": {
            "candidates": [{"id": 42, "name": "Carol"}],
            "ranking": [],
        },
    }
    result = parse_trace(raw)
    assert result.retrieved_candidates[0].id == "42"


# ---------------------------------------------------------------------------
# Test 5: parse_trace() maps response.ranking → ranking with 1-based ranks
# ---------------------------------------------------------------------------

def test_parse_trace_ranking_rank_is_one_based() -> None:
    """ranking entries have rank starting at 1 for the first entry."""
    raw = {
        "meta": {"testId": "t5", "timestamp": ""},
        "request": {"query": "q"},
        "response": {
            "candidates": [],
            "ranking": [
                {"id": "c1", "name": "Alice", "justification": "Best fit"},
                {"id": "c2", "name": "Bob", "justification": "Good fit"},
            ],
        },
    }
    result = parse_trace(raw)
    assert len(result.ranking) == 2
    assert result.ranking[0].rank == 1
    assert result.ranking[0].candidate.id == "c1"
    assert result.ranking[0].justification == "Best fit"
    assert result.ranking[1].rank == 2
    assert result.ranking[1].candidate.id == "c2"


def test_parse_trace_ranking_single_entry_rank_is_one() -> None:
    """A ranking with a single entry still gets rank=1."""
    raw = {
        "meta": {"testId": "t6", "timestamp": ""},
        "request": {"query": "q"},
        "response": {
            "candidates": [],
            "ranking": [{"id": "only", "name": "Solo"}],
        },
    }
    result = parse_trace(raw)
    assert result.ranking[0].rank == 1
    assert result.ranking[0].candidate.id == "only"


# ---------------------------------------------------------------------------
# Test 6: parse_trace() handles missing/empty response gracefully
# ---------------------------------------------------------------------------

def test_parse_trace_empty_response_does_not_crash() -> None:
    """parse_trace() with a completely empty response key returns empty lists."""
    raw = {
        "meta": {"testId": "t7", "timestamp": ""},
        "request": {"query": "q"},
        "response": {},
    }
    result = parse_trace(raw)
    assert result.retrieved_candidates == []
    assert result.ranking == []


def test_parse_trace_missing_response_key_does_not_crash() -> None:
    """parse_trace() with no response key at all returns empty lists."""
    raw = {
        "meta": {"testId": "t8", "timestamp": ""},
        "request": {"query": "q"},
    }
    result = parse_trace(raw)
    assert result.retrieved_candidates == []
    assert result.ranking == []
