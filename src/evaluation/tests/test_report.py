"""RED tests for category-free report.py and judge_run.py.

Verifies:
1. Import from evaluation.report
2. Import from evaluation.judge_run
3. Report JSON output does NOT contain 'category' in trace detail payloads
4. evaluate_traces rows do NOT contain 'category' key
"""
from __future__ import annotations

from typing import Any


# ── Import boundary ────────────────────────────────────────────────────────────

def test_report_importable():
    from evaluation.report import (  # noqa: F401
        build_report_data,
        evaluate_traces,
        summarize,
    )


def test_judge_run_importable():
    from evaluation.judge_run import (  # noqa: F401
        judge_rows,
        build_llm_results,
    )


# ── evaluate_traces rows have no category ─────────────────────────────────────

def _fake_trace() -> dict[str, Any]:
    return {
        "meta": {
            "query_id": "t1",
            "query": "busco dev",
            "error": None,
            "elapsed_seconds": 0.3,
            "expected_skills": ["Python"],
            "notes": "",
            "max_latency_seconds": None,
            "forbidden_in_output": [],
            "timestamp": "2026-01-01T00:00:00",
        },
        "queries": {
            "precise_query": "Python senior backend",
            "semantic_query": "async engineer",
            "bonus_query": "",
        },
        "search": {
            "precise": {
                "candidates": [{"id": "c1", "score": 0.9, "skills": ["Python"], "location": "BA"}],
                "query_used": "Python senior backend",
                "total_found": 1,
            },
            "semantic": {
                "candidates": [],
                "query_used": "async engineer",
                "total_found": 0,
            },
            "total_retrieved": 1,
        },
        "rerank": {
            "candidates": [{"id": "c1", "score": 0.95, "skills": ["Python"], "location": "BA"}],
            "total": 1,
        },
        "bonus": {
            "final_ranking": [{"id": "c1", "rank": 1, "score": 1.05, "skills": ["Python"], "location": "BA"}],
            "total": 1,
            "audit": {},
        },
    }


def test_evaluate_traces_rows_have_no_category():
    from evaluation.report import evaluate_traces

    rows = evaluate_traces([_fake_trace()])
    assert rows, "Expected at least one row"
    for row in rows:
        assert "category" not in row, (
            f"evaluate_traces row must NOT contain 'category'. Keys: {list(row)}"
        )


def test_summarize_trace_has_no_category():
    """_summarize_trace output must NOT include 'category' key."""
    from evaluation.report import _summarize_trace

    result = _summarize_trace(_fake_trace())
    assert "category" not in result, (
        f"_summarize_trace must NOT contain 'category'. Keys: {list(result)}"
    )


def test_build_report_data_traces_have_no_category(tmp_path):
    """build_report_data traces dict must not embed 'category' in any value."""
    from evaluation.report import build_report_data

    data = build_report_data(tmp_path, [_fake_trace()])
    traces = data.get("traces", {})
    for qid, td in traces.items():
        assert "category" not in td, (
            f"Trace detail for '{qid}' must NOT contain 'category'. Keys: {list(td)}"
        )
    # Also check deterministic rows
    for row in data["deterministic"].get("rows", []):
        assert "category" not in row, (
            f"deterministic row must NOT contain 'category'. Keys: {list(row)}"
        )


def test_judge_rows_have_no_category():
    """judge_rows output rows must NOT contain 'category'."""
    from evaluation.judge_run import judge_rows

    class _FakeMetric:
        __name__ = "FakeMetric"
        score = 1.0

        def measure(self, _tc):
            pass

        def is_successful(self):
            return True

        @property
        def reason(self):
            return "ok"

    rows = judge_rows([_fake_trace()], [_FakeMetric()])
    assert rows, "Expected at least one row"
    for row in rows:
        assert "category" not in row, (
            f"judge_rows row must NOT contain 'category'. Keys: {list(row)}"
        )
