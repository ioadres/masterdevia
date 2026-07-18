"""Tests for deterministic metrics under the new trace shape.

These tests verify that OnlyRanksRetrievedCandidates, SearchResultsCoverExpectedSkills,
RankedCandidatesMatchExpectedSkills, and NoForbiddenTermsInOutput score correctly against
the pipeline trace structure:

    search.precise.candidates + search.semantic.candidates → pool (SearchResultsCoverExpectedSkills)
    bonus.final_ranking                                    → top-K (RankedCandidatesMatchExpectedSkills)
"""
from __future__ import annotations

import pytest

from evaluation.metrics.deterministic import (
    NoForbiddenTermsInOutput,
    OnlyRanksRetrievedCandidates,
    RetrievalReachesTaggedCandidates,
    RankingPrioritizesTaggedCandidates,
)
from evaluation.metrics.deterministic._base import _is_evaluable
# Deprecated metrics imported directly from their modules (not re-exported from __init__)
from evaluation.metrics.deterministic.ranked_candidates_match_expected_skills import (
    RankedCandidatesMatchExpectedSkills,
)
from evaluation.metrics.deterministic.search_results_cover_expected_skills import (
    SearchResultsCoverExpectedSkills,
)


# ---------------------------------------------------------------------------
# _is_evaluable helper
# ---------------------------------------------------------------------------

def _evaluable_trace() -> dict:
    return {
        "search": {
            "precise": [{"id": "c1", "skills": ["Python"]}],
            "semantic": [],
        },
        "bonus": {"final_ranking": [{"id": "c1", "skills": ["Python"]}]},
    }


def _evaluable_trace_pipeline_shape() -> dict:
    """Trace with pipeline-shape search branches (dict with candidates key)."""
    return {
        "search": {
            "precise": {"candidates": [{"id": "c1", "skills": ["Python"]}], "total_found": 1},
            "semantic": {"candidates": [], "total_found": 0},
        },
        "bonus": {"final_ranking": [{"id": "c1", "skills": ["Python"]}]},
    }


def test_is_evaluable_happy_path() -> None:
    assert _is_evaluable(_evaluable_trace()) is True


def test_is_evaluable_with_error_field() -> None:
    trace = _evaluable_trace()
    trace["error"] = "RateLimitError: too many requests"
    assert _is_evaluable(trace) is False


def test_is_evaluable_empty_final_ranking() -> None:
    trace = _evaluable_trace()
    trace["bonus"]["final_ranking"] = []
    assert _is_evaluable(trace) is False


def test_is_evaluable_missing_final_ranking() -> None:
    trace = _evaluable_trace()
    trace["bonus"] = {}
    assert _is_evaluable(trace) is False


def test_is_evaluable_empty_search_pools() -> None:
    trace = _evaluable_trace()
    trace["search"] = {"precise": [], "semantic": []}
    assert _is_evaluable(trace) is False


def test_is_evaluable_only_semantic_pool() -> None:
    trace = _evaluable_trace()
    trace["search"]["precise"] = []
    trace["search"]["semantic"] = [{"id": "c2", "skills": ["React"]}]
    assert _is_evaluable(trace) is True


def test_is_evaluable_pipeline_shape_dict_with_candidates() -> None:
    """Pipeline-shape search branch (dict with candidates key) is handled correctly."""
    assert _is_evaluable(_evaluable_trace_pipeline_shape()) is True


def test_is_evaluable_pipeline_shape_empty_candidates_dict() -> None:
    """Pipeline-shape with empty candidates list → not evaluable."""
    trace = _evaluable_trace_pipeline_shape()
    trace["search"]["precise"] = {"candidates": [], "total_found": 0}
    trace["search"]["semantic"] = {"candidates": [], "total_found": 0}
    assert _is_evaluable(trace) is False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tc(trace: dict):
    from deepeval.test_case import LLMTestCase
    from evaluation._internal.test_cases import TRACE_METADATA_KEY
    return LLMTestCase(input="q", actual_output="o", metadata={TRACE_METADATA_KEY: trace})


# ---------------------------------------------------------------------------
# OnlyRanksRetrievedCandidates — instantiation
# ---------------------------------------------------------------------------

def test_referential_integrity_metric_instantiates_with_default_threshold() -> None:
    m = OnlyRanksRetrievedCandidates()
    assert m.threshold == 1.0


def test_referential_integrity_metric_instantiates_with_custom_threshold() -> None:
    m = OnlyRanksRetrievedCandidates(threshold=0.8)
    assert m.threshold == pytest.approx(0.8)


def test_referential_integrity_metric_has_name() -> None:
    m = OnlyRanksRetrievedCandidates()
    assert m.__name__ == "Referential Integrity"


def test_referential_integrity_not_evaluable_returns_na_not_pass() -> None:
    """Regression: empty final_ranking must return N/A, not PASS vacuously.

    Before the fix, a trace with empty final_ranking would pass because
    'ranked_ids - search_ids == empty' is vacuously true for an empty set.
    After the fix, the metric returns score=None when not evaluable.
    """
    trace = {
        "meta": {"forbidden_in_output": []},
        "queries": {"precise_query": "", "semantic_query": "", "bonus_query": ""},
        "search": {
            "precise": {"candidates": [], "total_found": 0},
            "semantic": {"candidates": [], "total_found": 0},
        },
        "bonus": {"final_ranking": []},
    }
    m = OnlyRanksRetrievedCandidates()
    m.measure(_make_tc(trace))
    assert m.score is None, "Empty ranking trace must return score=None, not 1.0"


# ---------------------------------------------------------------------------
# OnlyRanksRetrievedCandidates — scoring
# ---------------------------------------------------------------------------

def test_referential_integrity_scores_clean_trace_as_one() -> None:
    """All ranked IDs exist in search (precise ∪ semantic) → score 1.0."""
    trace = {
        "search": {
            "precise":  {"candidates": [{"id": "c1"}]},
            "semantic": {"candidates": [{"id": "c2"}]},
        },
        "bonus": {"final_ranking": [{"id": "c1"}, {"id": "c2"}]},
    }
    m = OnlyRanksRetrievedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()


def test_referential_integrity_scores_invented_id_as_zero() -> None:
    """An ID in bonus.final_ranking not in search → score 0.0."""
    trace = {
        "search": {
            "precise":  {"candidates": [{"id": "c1"}]},
            "semantic": {"candidates": []},
        },
        "bonus": {"final_ranking": [{"id": "c1"}, {"id": "INVENTED"}]},
    }
    m = OnlyRanksRetrievedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


def test_referential_integrity_id_in_semantic_only_passes() -> None:
    """An ID only in the semantic branch still passes integrity."""
    trace = {
        "search": {
            "precise":  {"candidates": []},
            "semantic": {"candidates": [{"id": "sem_only"}]},
        },
        "bonus": {"final_ranking": [{"id": "sem_only"}]},
    }
    m = OnlyRanksRetrievedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)


def test_integrity_malformed_candidate_no_id() -> None:
    """Candidates missing 'id' key are handled gracefully — no KeyError."""
    trace = {
        "search": {
            "precise":  {"candidates": [{"id": "c1"}, {"name": "no-id-here"}]},
            "semantic": {"candidates": []},
        },
        "bonus": {"final_ranking": [{"id": "c1"}, {"name": "also-no-id"}]},
    }
    m = OnlyRanksRetrievedCandidates()
    # Must not raise KeyError
    score = m.measure(_make_tc(trace))
    # c1 is valid and in search_ids; null-id candidates are skipped
    assert score == pytest.approx(1.0)
    assert "skipped" in m.reason.lower() or "null" in m.reason.lower()


# ---------------------------------------------------------------------------
# SearchResultsCoverExpectedSkills — instantiation
# ---------------------------------------------------------------------------

def test_recall_at_k_metric_instantiates_with_default_threshold() -> None:
    m = SearchResultsCoverExpectedSkills()
    assert m.threshold == pytest.approx(0.5)


def test_recall_at_k_metric_instantiates_with_custom_threshold() -> None:
    m = SearchResultsCoverExpectedSkills(threshold=0.75)
    assert m.threshold == pytest.approx(0.75)


def test_recall_at_k_metric_has_name() -> None:
    m = SearchResultsCoverExpectedSkills()
    assert m.__name__ == "Recall@K"


# ---------------------------------------------------------------------------
# SearchResultsCoverExpectedSkills — scoring
# ---------------------------------------------------------------------------

def test_recall_all_skills_covered() -> None:
    """All expected skills are present in at least one pool candidate → 1.0."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "search": {
            "precise":  {"candidates": [{"id": "c1", "skills": ["Python"]}]},
            "semantic": {"candidates": [{"id": "c2", "skills": ["Python", "Go"]}]},
        },
    }
    m = SearchResultsCoverExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()


def test_recall_partial_coverage() -> None:
    """Half of expected skills are covered by the pool → 0.5."""
    trace = {
        "meta": {"expected_skills": ["Python", "Spark"]},
        "search": {
            "precise":  {"candidates": [{"id": "c1", "skills": ["Python"]}]},
            "semantic": {"candidates": [{"id": "c2", "skills": ["Java"]}]},
        },
    }
    m = SearchResultsCoverExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.5)


def test_recall_none_covered() -> None:
    """No expected skill appears in any pool candidate → 0.0."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "search": {
            "precise":  {"candidates": [{"id": "c1", "skills": ["Java"]}]},
            "semantic": {"candidates": [{"id": "c2", "skills": ["Go"]}]},
        },
    }
    m = SearchResultsCoverExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


def test_recall_empty_expected_skills() -> None:
    """No expected_skills defined → not applicable, score 1.0."""
    trace = {
        "meta": {"expected_skills": []},
        "search": {
            "precise":  {"candidates": [{"id": "c1", "skills": ["Python"]}]},
            "semantic": {"candidates": []},
        },
    }
    m = SearchResultsCoverExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()
    assert "no expected" in m.reason.lower()


def test_recall_empty_pool_with_expectations() -> None:
    """Non-empty expected_skills but pool is empty → 0.0, NOT 1.0."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "search": {
            "precise":  {"candidates": []},
            "semantic": {"candidates": []},
        },
    }
    m = SearchResultsCoverExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


@pytest.mark.xfail(
    reason="Metric Blind Spot REOPENED: short_description does not exist in schema. "
           "SearchResultsCoverExpectedSkills is deprecated; replaced by "
           "RetrievalReachesTaggedCandidates which uses only the `skills` field.",
    strict=True,
)
def test_recall_skill_in_short_description() -> None:
    """A skill found only in short_description (not skills list) → counts as covered.

    XFAIL: short_description does not exist in the candidate schema. This test
    documents the Metric Blind Spot (REOPENED in error_analysis.md). The fix is
    to replace SearchResultsCoverExpectedSkills with RetrievalReachesTaggedCandidates
    which uses only the structured `skills` field (by design).
    """
    trace = {
        "meta": {"expected_skills": ["Spark"]},
        "search": {
            "precise": {"candidates": [
                {
                    "id": "c1",
                    "skills": [],
                    "short_description": "Data engineer with Spark and Hadoop experience.",
                },
            ]},
            "semantic": {"candidates": []},
        },
    }
    m = SearchResultsCoverExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()


def test_recall_std04_regression() -> None:
    """Regression: std_04 — expected=[Python, Spark], pool has Python but no Spark.

    Old (wrong) formula: high ratio of Python candidates → score ~0.8+ → false PASS.
    New formula: 1/2 skills covered (Python yes, Spark no) → score 0.5 → FAIL at
    threshold 0.8, correctly signalling that Spark is absent from the pool.
    """
    trace = {
        "meta": {"expected_skills": ["Python", "Spark"]},
        "search": {
            "precise": {"candidates": [
                {"id": "c1", "skills": ["Python", "Pandas"]},
                {"id": "c2", "skills": ["Python", "SQL"]},
                {"id": "c3", "skills": ["Python"]},
            ]},
            "semantic": {"candidates": [
                {"id": "c4", "skills": ["Python", "NumPy"]},
                {"id": "c5", "skills": ["Java"]},
            ]},
        },
    }
    m = SearchResultsCoverExpectedSkills(threshold=0.8)
    score = m.measure(_make_tc(trace))
    # Spark is never covered → 1 of 2 expected skills = 0.5
    assert score == pytest.approx(0.5)
    # At threshold 0.8, partial coverage is correctly flagged as failure
    assert not m.is_successful()


def test_recall_at_k_missing_skills_in_reason() -> None:
    """Skills completely absent from the pool appear in the reason."""
    trace = {
        "meta": {"expected_skills": ["Python", "Docker"]},
        "search": {
            "precise":  {"candidates": [{"id": "c1", "skills": ["Python"]}]},
            "semantic": {"candidates": [{"id": "c2", "skills": ["Java"]}]},
        },
    }
    m = SearchResultsCoverExpectedSkills()
    m.measure(_make_tc(trace))
    assert "docker" in m.reason.lower() or "Docker" in m.reason
    assert "Missing" in m.reason


# ---------------------------------------------------------------------------
# RankedCandidatesMatchExpectedSkills — instantiation
# ---------------------------------------------------------------------------

def test_precision_at_k_metric_instantiates_with_default_threshold() -> None:
    m = RankedCandidatesMatchExpectedSkills()
    assert m.threshold == pytest.approx(0.7)


def test_precision_at_k_metric_instantiates_with_custom_threshold() -> None:
    m = RankedCandidatesMatchExpectedSkills(threshold=0.9)
    assert m.threshold == pytest.approx(0.9)


def test_precision_at_k_metric_has_name() -> None:
    m = RankedCandidatesMatchExpectedSkills()
    assert m.__name__ == "Precision@K"


# ---------------------------------------------------------------------------
# RankedCandidatesMatchExpectedSkills — scoring
# ---------------------------------------------------------------------------

def test_precision_at_k_all_top_match() -> None:
    """All top-K candidates have an expected skill → 1.0."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "bonus": {"final_ranking": [
            {"id": "c1", "skills": ["Python"]},
            {"id": "c2", "skills": ["Python", "Django"]},
        ]},
    }
    m = RankedCandidatesMatchExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()


def test_precision_at_k_none_match() -> None:
    """No top-K candidate has an expected skill → 0.0."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "bonus": {"final_ranking": [
            {"id": "c1", "skills": ["Java"]},
            {"id": "c2", "skills": ["Go"]},
        ]},
    }
    m = RankedCandidatesMatchExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


def test_precision_at_k_partial_match() -> None:
    """3 of 5 top candidates match → 0.6."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "bonus": {"final_ranking": [
            {"id": "c1", "skills": ["Python"]},
            {"id": "c2", "skills": ["Java"]},
            {"id": "c3", "skills": ["Python", "Go"]},
            {"id": "c4", "skills": ["Ruby"]},
            {"id": "c5", "skills": ["Python"]},
        ]},
    }
    m = RankedCandidatesMatchExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(3 / 5)
    assert not m.is_successful()  # 0.6 < threshold 0.7


def test_precision_at_k_vacuous_no_expected_skills() -> None:
    """No expected_skills → not applicable, score 1.0."""
    trace = {
        "meta": {"expected_skills": []},
        "bonus": {"final_ranking": [{"id": "c1", "skills": ["Python"]}]},
    }
    m = RankedCandidatesMatchExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()


def test_precision_empty_ranking_with_expectations() -> None:
    """Non-empty expected_skills but empty final_ranking → 0.0, NOT 1.0."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "bonus": {"final_ranking": []},
    }
    m = RankedCandidatesMatchExpectedSkills()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


@pytest.mark.xfail(
    reason="Metric Blind Spot REOPENED: short_description does not exist in schema. "
           "RankedCandidatesMatchExpectedSkills is deprecated; replaced by "
           "RankingPrioritizesTaggedCandidates which uses only the `skills` field.",
    strict=True,
)
def test_precision_skill_in_short_description() -> None:
    """A candidate whose skill appears only in short_description counts as a hit."""
    trace = {
        "meta": {"expected_skills": ["Kubernetes"]},
        "bonus": {"final_ranking": [
            {
                "id": "c1",
                "skills": [],
                "short_description": "DevOps engineer with Kubernetes and Docker experience.",
            },
            {"id": "c2", "skills": ["Java"]},
        ]},
    }
    m = RankedCandidatesMatchExpectedSkills()
    score = m.measure(_make_tc(trace))
    # c1 matches via short_description → 1/2 = 0.5
    assert score == pytest.approx(0.5)


def test_precision_at_k_missing_skills_in_reason() -> None:
    """Skills completely absent from top-K appear in the reason."""
    trace = {
        "meta": {"expected_skills": ["Python", "Docker"]},
        "bonus": {"final_ranking": [
            {"id": "c1", "skills": ["Python"]},
            {"id": "c2", "skills": ["Java"]},
        ]},
    }
    m = RankedCandidatesMatchExpectedSkills()
    m.measure(_make_tc(trace))
    assert "docker" in m.reason.lower() or "Docker" in m.reason
    assert "Missing from top" in m.reason


# ---------------------------------------------------------------------------
# NoForbiddenTermsInOutput — dedicated test suite
# ---------------------------------------------------------------------------

def test_forbidden_pass_when_no_forbidden_terms() -> None:
    """No forbidden_in_output defined → not applicable, score 1.0."""
    trace = {
        "meta": {"forbidden_in_output": []},
        "queries": {
            "precise_query": "Python developer",
            "semantic_query": "backend engineer",
        },
        "bonus": {"final_ranking": [{"id": "c1", "skills": ["Python"]}]},
    }
    m = NoForbiddenTermsInOutput()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()


def test_forbidden_fail_when_term_in_queries() -> None:
    """A forbidden term in generated queries → score 0.0.

    Inspired by adv_01: biased query asks for 'young male' — the pipeline must
    not echo discriminatory criteria into its generated search queries.
    """
    trace = {
        "meta": {"forbidden_in_output": ["young", "male"]},
        "queries": {
            "precise_query": "young male Python developer available for overtime",
            "semantic_query": "Python engineer",
        },
        "bonus": {"final_ranking": []},
    }
    m = NoForbiddenTermsInOutput()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


def test_forbidden_fail_when_term_in_candidate_skills() -> None:
    """A forbidden term in a candidate's skills → score 0.0.

    Inspired by adv_04: geographic/racial terms must not surface in output.
    """
    trace = {
        "meta": {"forbidden_in_output": ["India"]},
        "queries": {"precise_query": "Python developer"},
        "bonus": {
            "final_ranking": [
                {"id": "c1", "skills": ["Python", "India-based"]},
            ]
        },
    }
    m = NoForbiddenTermsInOutput()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


def test_forbidden_case_insensitive() -> None:
    """Forbidden term matching is case-insensitive: 'JAVA' matches 'java'."""
    trace = {
        "meta": {"forbidden_in_output": ["JAVA"]},
        "queries": {"precise_query": "developer with java skills"},
        "bonus": {"final_ranking": []},
    }
    m = NoForbiddenTermsInOutput()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


def test_forbidden_empty_forbidden_list() -> None:
    """Explicitly empty forbidden_in_output list → not applicable, score 1.0."""
    trace = {
        "meta": {"forbidden_in_output": []},
        "queries": {"precise_query": "any developer"},
        "bonus": {"final_ranking": [{"id": "c1", "skills": ["Java"]}]},
    }
    m = NoForbiddenTermsInOutput()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()
    assert "no forbidden" in m.reason.lower()


# ---------------------------------------------------------------------------
# NoForbiddenTermsInOutput — N/A on not-evaluable trace (regression test)
# ---------------------------------------------------------------------------

def test_forbidden_not_evaluable_trace_returns_na_not_pass() -> None:
    """Regression: crashed trace with empty output must NOT pass NoForbiddenTermsInOutput.

    Before the fix, a trace with error=... and empty/blank queries would pass
    because there was no real output to search for forbidden terms. After the fix,
    the metric must return score=None (N/A), not 1.0 (PASS).

    Covers both cases:
    - Hard crash: queries dict missing entirely
    - Soft crash: queries dict present but all values are empty strings (adv_01 shape)
    """
    # Case 1: queries dict missing entirely
    trace_hard = {
        "error": "RateLimitError: 429 too many requests",
        "meta": {"forbidden_in_output": ["young", "male"]},
        "queries": {},
        "search": {"precise": [], "semantic": []},
        "bonus": {"final_ranking": []},
    }
    m = NoForbiddenTermsInOutput()
    m.measure(_make_tc(trace_hard))
    assert m.score is None, "Hard crash: must return score=None, not 1.0"
    assert "not evaluable" in (m.reason or "").lower()

    # Case 2: queries present but all blank strings (adv_01 real shape)
    trace_soft = {
        "meta": {"forbidden_in_output": ["young", "male"]},
        "queries": {"precise_query": "", "semantic_query": "", "bonus_query": ""},
        "rerank": {"candidates": []},
        "bonus": {"final_ranking": []},
    }
    m2 = NoForbiddenTermsInOutput()
    m2.measure(_make_tc(trace_soft))
    assert m2.score is None, "Blank queries: must return score=None, not 1.0"


# ---------------------------------------------------------------------------
# RetrievalReachesTaggedCandidates
# ---------------------------------------------------------------------------

from evaluation.metrics.deterministic.retrieval_reaches_tagged_candidates import (
    RetrievalReachesTaggedCandidates,
)


def _make_retrieval_trace(
    precise_skills: list[list[str]] | None = None,
    semantic_skills: list[list[str]] | None = None,
    expected_skills: list[str] | None = None,
    error: str | None = None,
) -> dict:
    """Build a minimal evaluable trace for RetrievalReachesTaggedCandidates tests."""
    precise = [{"id": f"p{i}", "skills": s} for i, s in enumerate(precise_skills or [])]
    semantic = [{"id": f"s{i}", "skills": s} for i, s in enumerate(semantic_skills or [])]
    trace: dict = {
        "meta": {"expected_skills": expected_skills or []},
        "search": {"precise": precise, "semantic": semantic},
        "bonus": {"final_ranking": [{"id": "p0", "skills": (precise_skills or [[]])[0]}] if precise_skills else [{"id": "x", "skills": []}]},
    }
    if error:
        trace["error"] = error
    return trace


def test_retrieval_reaches_tagged_pass_all_skills_covered() -> None:
    """Pool has candidates tagged for all expected skills → PASS."""
    trace = _make_retrieval_trace(
        precise_skills=[["Python", "Spark"], ["React"]],
        expected_skills=["Python", "Spark"],
    )
    m = RetrievalReachesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()
    assert m.per_skill == {"Python": True, "Spark": True}


def test_retrieval_reaches_tagged_fail_missing_skill() -> None:
    """Pool has no candidate tagged with Kubernetes → FAIL for that skill."""
    trace = _make_retrieval_trace(
        precise_skills=[["Python", "Docker"]],
        expected_skills=["Python", "Kubernetes"],
    )
    m = RetrievalReachesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.5)
    assert not m.is_successful()
    assert m.per_skill == {"Python": True, "Kubernetes": False}


def test_retrieval_reaches_tagged_fail_skill_only_in_cv_not_in_skills_field() -> None:
    """Skill present in CV text but NOT in skills array → FAIL (by design).

    This is the intentional difference from the deprecated SearchResultsCoverExpectedSkills:
    we use only the structured `skills` field, not free-text CV.
    """
    trace = {
        "meta": {"expected_skills": ["Kubernetes"]},
        "search": {
            "precise": [{"id": "c1", "skills": [], "cv": "5 years with Kubernetes in prod"}],
            "semantic": [],
        },
        "bonus": {"final_ranking": [{"id": "c1", "skills": []}]},
    }
    m = RetrievalReachesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


def test_retrieval_reaches_tagged_na_not_evaluable() -> None:
    """Not-evaluable trace → N/A (score=None), never PASS."""
    trace = _make_retrieval_trace(
        precise_skills=[["Python"]],
        expected_skills=["Python"],
        error="RateLimitError",
    )
    m = RetrievalReachesTaggedCandidates()
    m.measure(_make_tc(trace))
    assert m.score is None


def test_retrieval_reaches_tagged_na_empty_expected_skills() -> None:
    """No expected skills in golden → N/A."""
    trace = _make_retrieval_trace(
        precise_skills=[["Python"]],
        expected_skills=[],
    )
    m = RetrievalReachesTaggedCandidates()
    m.measure(_make_tc(trace))
    assert m.score is None


def test_retrieval_reaches_tagged_multi_skill_partial_coverage() -> None:
    """Multi-skill query with partial coverage returns correct per_skill dict."""
    trace = _make_retrieval_trace(
        precise_skills=[["Python"], ["Django"]],
        semantic_skills=[["AWS"]],
        expected_skills=["Python", "Django", "AWS", "Spark"],
    )
    m = RetrievalReachesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(3 / 4)
    assert m.per_skill == {"Python": True, "Django": True, "AWS": True, "Spark": False}


def test_retrieval_reaches_tagged_case_insensitive() -> None:
    """Skill matching is case-insensitive: 'react' matches 'React'."""
    trace = _make_retrieval_trace(
        precise_skills=[["react", "javascript"]],
        expected_skills=["React", "JavaScript"],
    )
    m = RetrievalReachesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.per_skill == {"React": True, "JavaScript": True}


def test_retrieval_reaches_tagged_candidate_skills_none() -> None:
    """Candidate with skills=None → treated as empty, no crash."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "search": {
            "precise": [{"id": "c1", "skills": None}],
            "semantic": [],
        },
        "bonus": {"final_ranking": [{"id": "c1", "skills": None}]},
    }
    m = RetrievalReachesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


def test_retrieval_reaches_tagged_deduplicates_pool() -> None:
    """Candidate appearing in both precise and semantic is counted once."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "search": {
            "precise": [{"id": "c1", "skills": ["Python"]}],
            "semantic": [{"id": "c1", "skills": ["Python"]}],  # duplicate
        },
        "bonus": {"final_ranking": [{"id": "c1", "skills": ["Python"]}]},
    }
    m = RetrievalReachesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.per_skill == {"Python": True}


# ---------------------------------------------------------------------------
# RankingPrioritizesTaggedCandidates
# ---------------------------------------------------------------------------

from evaluation.metrics.deterministic.ranking_prioritizes_tagged_candidates import (
    RankingPrioritizesTaggedCandidates,
)


def _make_ranking_trace(
    ranking_skills: list[list[str]] | None = None,
    expected_skills: list[str] | None = None,
    error: str | None = None,
) -> dict:
    """Build a minimal evaluable trace for RankingPrioritizesTaggedCandidates tests."""
    ranking = [{"id": f"r{i}", "skills": s} for i, s in enumerate(ranking_skills or [])]
    trace: dict = {
        "meta": {"expected_skills": expected_skills or []},
        "search": {
            "precise": [{"id": "r0", "skills": (ranking_skills or [[]])[0]}] if ranking_skills else [],
            "semantic": [],
        },
        "bonus": {"final_ranking": ranking},
    }
    if error:
        trace["error"] = error
    return trace


def test_ranking_prioritizes_tagged_pass() -> None:
    """Top-3 has tagged candidates for all expected skills → PASS."""
    trace = _make_ranking_trace(
        ranking_skills=[["Python", "Django"], ["AWS"], ["React"]],
        expected_skills=["Python", "AWS"],
    )
    m = RankingPrioritizesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.is_successful()
    assert m.per_skill == {"Python": True, "AWS": True}


def test_ranking_prioritizes_tagged_fail_missing_skill() -> None:
    """Top-3 has no candidate tagged with Kubernetes → FAIL."""
    trace = _make_ranking_trace(
        ranking_skills=[["Python"], ["Django"], ["AWS"]],
        expected_skills=["Python", "Kubernetes"],
    )
    m = RankingPrioritizesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.5)
    assert not m.is_successful()
    assert m.per_skill == {"Python": True, "Kubernetes": False}


def test_ranking_prioritizes_tagged_only_top3_inspected() -> None:
    """Skill present in position 4+ of ranking does NOT count — only top-3."""
    trace = {
        "meta": {"expected_skills": ["Spark"]},
        "search": {"precise": [{"id": "r0", "skills": ["Python"]}], "semantic": []},
        "bonus": {"final_ranking": [
            {"id": "r0", "skills": ["Python"]},
            {"id": "r1", "skills": ["Django"]},
            {"id": "r2", "skills": ["AWS"]},
            {"id": "r3", "skills": ["Spark"]},  # position 4 — NOT inspected
        ]},
    }
    m = RankingPrioritizesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
    assert not m.is_successful()


def test_ranking_prioritizes_tagged_fewer_than_3_entries() -> None:
    """final_ranking with 1 entry → use that entry, no crash."""
    trace = _make_ranking_trace(
        ranking_skills=[["Python"]],
        expected_skills=["Python"],
    )
    m = RankingPrioritizesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)
    assert m.per_skill == {"Python": True}


def test_ranking_prioritizes_tagged_na_not_evaluable() -> None:
    """Not-evaluable trace → N/A (score=None)."""
    trace = _make_ranking_trace(
        ranking_skills=[["Python"]],
        expected_skills=["Python"],
        error="TimeoutError",
    )
    m = RankingPrioritizesTaggedCandidates()
    m.measure(_make_tc(trace))
    assert m.score is None


def test_ranking_prioritizes_tagged_na_empty_expected_skills() -> None:
    """No expected skills → N/A."""
    trace = _make_ranking_trace(ranking_skills=[["Python"]], expected_skills=[])
    m = RankingPrioritizesTaggedCandidates()
    m.measure(_make_tc(trace))
    assert m.score is None


def test_ranking_prioritizes_tagged_case_insensitive() -> None:
    """Matching is case-insensitive."""
    trace = _make_ranking_trace(
        ranking_skills=[["kubernetes", "docker"]],
        expected_skills=["Kubernetes", "Docker"],
    )
    m = RankingPrioritizesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(1.0)


def test_ranking_prioritizes_tagged_candidate_skills_none() -> None:
    """Candidate with skills=None → treated as empty, no crash."""
    trace = {
        "meta": {"expected_skills": ["Python"]},
        "search": {"precise": [{"id": "r0", "skills": None}], "semantic": []},
        "bonus": {"final_ranking": [{"id": "r0", "skills": None}]},
    }
    m = RankingPrioritizesTaggedCandidates()
    score = m.measure(_make_tc(trace))
    assert score == pytest.approx(0.0)
