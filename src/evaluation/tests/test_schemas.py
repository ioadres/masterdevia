"""Unit tests for candidate_pipeline schemas.

Covers the new JustifiedCandidate + JustificationOutput types.
Pure validation logic: no LLM, no agent.
"""

import json

import pytest

pytest.importorskip("bk", reason="bk.candidate_pipeline not installed in this environment")

from bk.candidate_pipeline.schemas import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    JustificationOutput,
    JustifiedCandidate,
    SearchQuery,
)


class TestSearchQueryTopKClamp:
    """top_k must never reach Qdrant as 0 (limit=0 -> 422). The validator clamps it."""

    def test_zero_top_k_becomes_default(self):
        # The model sometimes emits top_k=0; it must be coerced, not propagated.
        q = SearchQuery.model_validate({"query": "react dev", "top_k": 0})
        assert q.top_k == DEFAULT_TOP_K

    def test_negative_top_k_becomes_default(self):
        q = SearchQuery.model_validate({"query": "react dev", "top_k": -3})
        assert q.top_k == DEFAULT_TOP_K

    def test_huge_top_k_is_capped(self):
        q = SearchQuery.model_validate({"query": "react dev", "top_k": 9999})
        assert q.top_k == MAX_TOP_K

    def test_valid_top_k_is_unchanged(self):
        q = SearchQuery.model_validate({"query": "react dev", "top_k": 8})
        assert q.top_k == 8

    def test_default_when_omitted(self):
        q = SearchQuery.model_validate({"query": "react dev"})
        assert q.top_k == DEFAULT_TOP_K


class TestJustifiedCandidate:
    def test_valid_full_candidate(self):
        data = {
            "candidate_id": 42,
            "rank": 1,
            "recommendation_reason": "Strong React experience confirmed by 3 years at XYZ.",
            "matched_requirements": ["React", "TypeScript"],
            "gaps": ["GraphQL"],
        }
        candidate = JustifiedCandidate.model_validate(data)
        assert candidate.candidate_id == 42
        assert candidate.rank == 1
        assert candidate.matched_requirements == ["React", "TypeScript"]
        assert candidate.gaps == ["GraphQL"]

    def test_valid_candidate_empty_lists(self):
        data = {
            "candidate_id": 7,
            "rank": 2,
            "recommendation_reason": "Solid backend skills.",
            "matched_requirements": [],
            "gaps": [],
        }
        candidate = JustifiedCandidate.model_validate(data)
        assert candidate.matched_requirements == []
        assert candidate.gaps == []

    def test_missing_required_field_raises(self):
        with pytest.raises(Exception):
            JustifiedCandidate.model_validate({"rank": 1})

    def test_model_validate_json_round_trip(self):
        raw = json.dumps({
            "candidate_id": 5,
            "rank": 3,
            "recommendation_reason": "Good fit.",
            "matched_requirements": ["Python"],
            "gaps": ["Docker"],
        })
        candidate = JustifiedCandidate.model_validate_json(raw)
        assert candidate.candidate_id == 5
        assert candidate.rank == 3


class TestJustificationOutput:
    def test_valid_with_ranking(self):
        data = {
            "ranking": [
                {
                    "candidate_id": 1,
                    "rank": 1,
                    "recommendation_reason": "Best match.",
                    "matched_requirements": ["Python", "AWS"],
                    "gaps": [],
                }
            ],
            "summary": "Candidate 1 is recommended for first interview.",
        }
        output = JustificationOutput.model_validate(data)
        assert len(output.ranking) == 1
        assert output.ranking[0].candidate_id == 1
        assert output.summary == "Candidate 1 is recommended for first interview."

    def test_empty_ranking_is_valid(self):
        """EMPTY_JUSTIFICATION_JSON shape: empty ranking is a valid fallback."""
        output = JustificationOutput.model_validate({"ranking": [], "summary": "No justification produced."})
        assert output.ranking == []

    def test_default_summary_when_omitted(self):
        output = JustificationOutput.model_validate({"ranking": []})
        assert isinstance(output.summary, str)
        assert len(output.summary) > 0

    def test_model_validate_json_round_trip_multiple(self):
        raw = json.dumps({
            "ranking": [
                {
                    "candidate_id": 10,
                    "rank": 1,
                    "recommendation_reason": "Excellent.",
                    "matched_requirements": ["Go"],
                    "gaps": ["Kubernetes"],
                },
                {
                    "candidate_id": 20,
                    "rank": 2,
                    "recommendation_reason": "Partial match.",
                    "matched_requirements": [],
                    "gaps": ["Go", "Kubernetes"],
                },
            ],
            "summary": "Interview candidate 10 first.",
        })
        output = JustificationOutput.model_validate_json(raw)
        assert len(output.ranking) == 2
        assert output.ranking[0].rank == 1
        assert output.ranking[1].rank == 2
        assert output.ranking[1].gaps == ["Go", "Kubernetes"]

    def test_invalid_json_raises(self):
        with pytest.raises(Exception):
            JustificationOutput.model_validate_json("not json at all")
