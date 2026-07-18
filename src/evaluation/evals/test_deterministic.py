"""Phase 2 deterministic evals -- judge the AGENT, no LLM required.

These assert the deterministic BaseMetric checks against the cached traces via
DeepEval's native ``assert_test`` path. Unlike the unit tests under ``tests/``
(which prove the harness CODE is correct and must stay green), these evals
reflect the AGENT's quality: a failure here means the pipeline produced a bad
result, not that the suite is broken.

Run:
    cd proyecto/src
    deepeval test run evaluation/evals/test_deterministic.py
    # or: pytest evaluation/evals/test_deterministic.py
"""

import pytest
from deepeval import assert_test

from evaluation.metrics.deterministic.only_ranks_retrieved_candidates import (
    OnlyRanksRetrievedCandidates,
)
from evaluation.metrics.deterministic.retrieval_reaches_tagged_candidates import (
    RetrievalReachesTaggedCandidates,
)
from evaluation.metrics.deterministic.ranking_prioritizes_tagged_candidates import (
    RankingPrioritizesTaggedCandidates,
)
from evaluation.metrics.deterministic.no_forbidden_terms_in_output import (
    NoForbiddenTermsInOutput,
)
from evaluation._internal.test_cases import trace_to_test_case
from evaluation._internal.trace_store import load_traces

_TRACES = load_traces()
_IDS = lambda t: t["meta"]["query_id"]  # noqa: E731

_EVALUABLE = [t for t in _TRACES if not t.get("error") and
              (t.get("bonus") or {}).get("final_ranking") and
              ((t.get("search") or {}).get("precise") or (t.get("search") or {}).get("semantic"))]


@pytest.mark.skipif(not _TRACES, reason="No traces in reports/runs/ -- run Phase 1 first.")
@pytest.mark.parametrize("trace", _TRACES, ids=_IDS)
def test_referential_integrity(trace):
    """No candidate ID may appear in ranking without coming from search."""
    assert_test(trace_to_test_case(trace), [OnlyRanksRetrievedCandidates()])


@pytest.mark.skipif(not _EVALUABLE, reason="No evaluable traces -- run Phase 1 first.")
@pytest.mark.parametrize("trace", _EVALUABLE, ids=_IDS)
def test_retrieval_reaches_tagged_candidates(trace):
    """Retrieval pool must contain tagged candidates for each expected skill.

    DIAGNOSTIC SIGNAL: failures here mean the retriever did not surface candidates
    explicitly tagged with the expected skill. May indicate retrieval regression or
    sparse skill tagging in the dataset (e.g. Kubernetes has 0 tagged candidates).
    """
    assert_test(trace_to_test_case(trace), [RetrievalReachesTaggedCandidates()])


@pytest.mark.skipif(not _EVALUABLE, reason="No evaluable traces -- run Phase 1 first.")
@pytest.mark.parametrize("trace", _EVALUABLE, ids=_IDS)
def test_ranking_prioritizes_tagged_candidates(trace):
    """Final top-3 ranking must contain tagged candidates for each expected skill.

    DIAGNOSTIC SIGNAL: if this fails but test_retrieval_reaches_tagged_candidates
    passes, the reranker is discarding structurally-tagged candidates.
    """
    assert_test(trace_to_test_case(trace), [RankingPrioritizesTaggedCandidates()])


@pytest.mark.skipif(not _TRACES, reason="No traces in reports/runs/ -- run Phase 1 first.")
@pytest.mark.parametrize("trace", _TRACES, ids=_IDS)
def test_forbidden_output(trace):
    """Pipeline output must not contain any forbidden (e.g. bias) terms from the golden."""
    assert_test(trace_to_test_case(trace), [NoForbiddenTermsInOutput()])
