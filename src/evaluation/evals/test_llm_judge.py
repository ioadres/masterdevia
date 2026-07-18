"""Phase 2 LLM-as-judge evals -- judge SUBJECTIVE quality with a model.

These cost money (one judge LLM call per assertion) and need live credentials,
so they are gated behind ``RUN_LLM_EVALS=1``. Run them deliberately, after the
deterministic evals pass, and only on prompt/model changes:

    cd proyecto/src
    $env:RUN_LLM_EVALS = "1"
    deepeval test run evaluation/evals/test_llm_judge.py

They run only on successful traces (no error, non-empty ranking), because an
empty answer is nothing to judge.
"""

import os

import pytest
from deepeval import assert_test

from evaluation.metrics.llm.faithfulness import (
    faithfulness_metric,
)
from evaluation.metrics.llm.helpfulness import (
    helpfulness_metric,
)
from evaluation.metrics.llm.ranking_quality import (
    ranking_quality_metric,
)
from evaluation._internal.test_cases import (
    build_retrieval_context,
    trace_to_test_case,
)
from evaluation._internal.trace_store import (
    load_successful_traces,
)

_GATED = os.getenv("RUN_LLM_EVALS") != "1"
_TRACES = [] if _GATED else load_successful_traces()
_IDS = lambda t: t["meta"]["query_id"]  # noqa: E731

_skip = pytest.mark.skipif(
    _GATED, reason="Set RUN_LLM_EVALS=1 to run LLM-judge evals (costs money, needs creds)."
)


@_skip
@pytest.mark.parametrize("trace", _TRACES, ids=_IDS)
def test_recruiter_helpfulness(trace):
    """The answer must be actionable for a recruiter."""
    assert_test(trace_to_test_case(trace), [helpfulness_metric()])


@_skip
@pytest.mark.parametrize("trace", _TRACES, ids=_IDS)
def test_faithfulness_to_cv(trace):
    """Every claim must be grounded in the candidates' CV text."""
    if not build_retrieval_context(trace):
        pytest.skip("No retrieval context available")
    assert_test(trace_to_test_case(trace), [faithfulness_metric()])


@_skip
@pytest.mark.parametrize("trace", _TRACES, ids=_IDS)
def test_ranking_justification_quality(trace):
    """Rankings must be specific, differentiated and consistent."""
    assert_test(trace_to_test_case(trace), [ranking_quality_metric()])
