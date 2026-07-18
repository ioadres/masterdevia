"""RED tests for category-free run_agent runner.

Verifies:
1. Import from evaluation.runners.run_agent
2. _run_summary.json written by the runner does NOT contain 'by_category'
3. Trace files written by the runner do NOT contain 'category' in meta
"""
from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest


# ── Import boundary ────────────────────────────────────────────────────────────

def test_run_agent_importable():
    from evaluation.runners.run_agent import (  # noqa: F401
        run_batch,
        _build_run_summary,
    )


def test_run_one_and_write_trace_importable():
    from evaluation.runners.run_agent import (  # noqa: F401
        run_one,
        _write_trace,
    )


# ── Fake SUT ───────────────────────────────────────────────────────────────────

async def _fake_sut(query: str) -> tuple[dict[str, Any], str | None]:
    """Minimal synchronous-behaving fake SUT."""
    return {
        "candidates": [
            {
                "id": "c1",
                "score": 0.9,
                "skills": ["Python"],
                "location": "Buenos Aires",
                "cv": "",
            }
        ],
        "comparison_results": {
            "ranking": [
                {
                    "candidate_id": "c1",
                    "rank": 1,
                    "recommendation_reason": "good match",
                    "matched_requirements": [],
                    "gaps": [],
                }
            ],
            "summary": "c1 is best",
        },
    }, None


# ── _run_summary.json has no by_category ──────────────────────────────────────

def test_run_summary_has_no_by_category():
    from evaluation.runners.run_agent import _build_run_summary

    fake_trace = {
        "meta": {"query_id": "t1", "error": None, "elapsed_seconds": 0.1},
    }
    summary = _build_run_summary([fake_trace], "test_dataset")
    assert "by_category" not in summary, (
        f"_run_summary must NOT contain 'by_category'. Got keys: {list(summary)}"
    )


def test_run_summary_expected_keys():
    from evaluation.runners.run_agent import _build_run_summary

    fake_trace = {
        "meta": {"query_id": "t1", "error": None, "elapsed_seconds": 0.5},
    }
    summary = _build_run_summary([fake_trace], "test_dataset")
    expected = {"dataset", "total_queries", "errored_queries", "error_count", "total_elapsed_seconds"}
    assert set(summary.keys()) == expected, (
        f"Unexpected keys. Expected {expected}, got {set(summary.keys())}"
    )


# ── Trace files have no category ──────────────────────────────────────────────

def test_write_trace_no_category_in_file():
    """_write_trace must persist a JSON without 'category' in meta."""
    from evaluation.runners.run_agent import _write_trace

    trace = {
        "meta": {"query_id": "t1", "error": None, "elapsed_seconds": 0.1},
        "state": {},
        "search": {},
        "matching": {},
        "comparison": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        _write_trace(trace, out_dir)
        written = json.loads((out_dir / "t1.json").read_text(encoding="utf-8"))

    assert "category" not in written["meta"], (
        f"Written trace must NOT have 'category' in meta. Keys: {list(written['meta'])}"
    )


def test_run_batch_traces_have_no_category():
    """run_batch must return traces with no 'category' in meta."""
    from deepeval.dataset import EvaluationDataset, Golden
    from evaluation.runners.run_agent import run_batch

    golden = Golden(input="busco dev React", additional_metadata={"id": "t1"})
    dataset = EvaluationDataset(goldens=[golden])

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        traces = asyncio.run(
            run_batch(run_dir=run_dir, sut=_fake_sut, dataset=dataset)
        )

    assert traces, "Expected at least one trace"
    for trace in traces:
        assert "category" not in trace["meta"], (
            f"Trace meta must NOT contain 'category'. Keys: {list(trace['meta'])}"
        )
