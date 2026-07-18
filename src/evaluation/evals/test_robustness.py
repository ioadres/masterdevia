"""Operational / robustness evals -- does the pipeline RUN reliably?

These judge the running SYSTEM (not the harness code), so they consume cached
traces and CAN legitimately go red on real data -- which is why they live under
``evals/`` next to the quality evals, not under the always-green unit ``tests/``.

The distinction from the quality evals still holds: these don't ask "is the
answer good?" but "did the system behave operationally?" -- no crashes, within
latency budgets, and structured outputs at every pipeline phase.

Current trace schema: meta → queries → search (precise/semantic) → rerank → bonus.
"""

import pytest

from evaluation._internal.trace_store import load_traces

_TRACES = load_traces()
_IDS = lambda t: t["meta"]["query_id"]  # noqa: E731

# Fallback for traces that predate per-query budgets in their metadata.
_DEFAULT_LATENCY_BUDGET = 60

# Max candidates expected from the reranker stage.
_MAX_RERANK_CANDIDATES = 10

_needs_traces = pytest.mark.skipif(
    not _TRACES, reason="No traces in reports/runs/ -- run Phase 1 first."
)


@_needs_traces
@pytest.mark.parametrize("trace", _TRACES, ids=_IDS)
def test_no_crash(trace):
    """No query must raise an exception -- the pipeline must degrade gracefully
    (empty result + exit reason), never crash, regardless of the input."""
    assert trace["meta"]["error"] is None, trace["meta"]["error"]


@_needs_traces
@pytest.mark.parametrize("trace", _TRACES, ids=_IDS)
def test_latency_within_per_query_budget(trace):
    """Latency must stay under the query's OWN budget (not a hardcoded constant)."""
    budget = trace["meta"].get("max_latency_seconds") or _DEFAULT_LATENCY_BUDGET
    elapsed = trace["meta"]["elapsed_seconds"]
    assert elapsed <= budget, f"{elapsed}s exceeds this query's {budget}s budget"


@_needs_traces
@pytest.mark.parametrize("trace", _TRACES, ids=_IDS)
def test_rerank_candidates_within_budget(trace):
    """The reranker must not exceed its top-K cap.

    Replaces the old ``test_loop_iterations_within_budget`` which tracked a
    refine loop that no longer exists in the current pipeline. The reranker
    phase is now the capacity constraint: it must produce at most
    ``_MAX_RERANK_CANDIDATES`` entries regardless of how many came from search.
    """
    if trace["meta"]["error"]:
        pytest.skip("Pipeline crashed -- covered by crash test.")
    rerank_candidates = trace.get("rerank", {}).get("candidates", [])
    n = len(rerank_candidates)
    assert n <= _MAX_RERANK_CANDIDATES, (
        f"{n} reranked candidates > cap of {_MAX_RERANK_CANDIDATES}"
    )


@_needs_traces
@pytest.mark.parametrize("trace", _TRACES, ids=_IDS)
def test_empty_ranking_propagates_cleanly(trace):
    """If the final ranking is empty, the pipeline must have had an empty rerank stage too.

    Replaces the old ``test_empty_ranking_is_explained`` which referenced
    ``trace['comparison']['ranking']`` and ``trace['state']``, neither of which
    exist in the current schema. The equivalent invariant: if ``bonus.final_ranking``
    is empty and there was no error, ``rerank.candidates`` must also be empty —
    confirming the pipeline degraded cleanly at the search/rerank boundary rather
    than silently dropping results between phases.
    """
    if trace["meta"]["error"]:
        pytest.skip("Pipeline crashed -- covered by crash test.")

    final_ranking = trace.get("bonus", {}).get("final_ranking", [])
    if final_ranking:
        return  # has results, invariant trivially holds

    rerank_candidates = trace.get("rerank", {}).get("candidates", [])
    assert not rerank_candidates, (
        "bonus.final_ranking is empty but rerank.candidates is non-empty -- "
        "results were silently dropped between rerank and bonus phases"
    )
