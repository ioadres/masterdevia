"""Unit tests — SearchQueries tri-query schema contract.

RED phase: these assertions FAIL against the current two-field SearchQueries and
PASS only after bonus_query is added as a required field.

Import strategy:
    sys.modules is pre-seeded with MagicMock stubs for google.adk and
    retrieval.settings/hybrid/pipeline *before* the package is imported.
    This prevents the Settings() call in retrieval/settings.py from crashing
    (COHERE_API_KEY is not available in the test environment).
    retrieval.candidate is intentionally NOT mocked — it is a pure dataclass
    with no env dependency.
"""
import sys
from unittest.mock import MagicMock

# ── Pre-mock heavy dependencies ────────────────────────────────────────────
# Must happen before any import that transitively loads retrieval.settings or
# google.adk, because both initialise global singletons at import time.
for _m in (
    "google",
    "google.adk",
    "google.adk.workflow",
    "google.adk.agents.readonly_context",
    "google.adk.models",
    "google.adk.models.lite_llm",
    "retrieval.settings",
    "retrieval.hybrid",
    "retrieval.pipeline",
):
    sys.modules.setdefault(_m, MagicMock())

# ── Real imports (safe after mocking) ──────────────────────────────────────
import pytest
from pydantic import ValidationError

from match_candidate_offer_pipeline.schemas import (
    BonusAuditEntry,
    BonusAuditReport,
    BonusQuery,
    CandidateList,
    HypotheticalCV,
    PreciseQuery,
    SearchQueries,
)


# ══════════════════════════════════════════════════════════════════════════
# Per-agent output schemas — the 3-agent split introduces PreciseQuery + BonusQuery
# ══════════════════════════════════════════════════════════════════════════


class TestPerAgentOutputSchemas:
    """precise_agent and bonus_agent each emit a dedicated single-field schema."""

    def test_precise_query_schema_has_single_field(self):
        assert set(PreciseQuery.model_fields) == {"precise_query"}

    def test_bonus_query_schema_has_single_field(self):
        assert set(BonusQuery.model_fields) == {"bonus_query"}

    def test_precise_query_requires_its_field(self):
        with pytest.raises(ValidationError):
            PreciseQuery.model_validate({})

    def test_bonus_query_requires_its_field(self):
        with pytest.raises(ValidationError):
            BonusQuery.model_validate({})

    def test_precise_query_round_trip(self):
        assert PreciseQuery(precise_query="Backend Java, Spring").precise_query == (
            "Backend Java, Spring"
        )

    def test_bonus_query_round_trip(self):
        assert BonusQuery(bonus_query="Docker, AWS").bonus_query == "Docker, AWS"

    def test_precise_output_dict_feeds_search_queries(self):
        """The dict stored in state by output_key must rebuild SearchQueries.precise_query.

        output_key stores model_dump(exclude_none=True); the assemble node reads that
        dict back. Proves the per-agent schema is assembly-compatible.
        """
        dumped = PreciseQuery(precise_query="Go, gRPC").model_dump(exclude_none=True)
        assert dumped == {"precise_query": "Go, gRPC"}


# ══════════════════════════════════════════════════════════════════════════
# Phase 1.1 — SearchQueries must declare bonus_query as a required field
# ══════════════════════════════════════════════════════════════════════════


class TestSearchQueriesTriQuery:
    """SearchQueries must expose all three query fields; each is required."""

    def test_bonus_query_field_exists(self):
        """RED → GREEN: bonus_query must be declared in model_fields."""
        assert "bonus_query" in SearchQueries.model_fields

    def test_missing_bonus_query_raises_validation_error(self):
        """RED → GREEN: omitting bonus_query must fail validation.

        Currently SearchQueries only has precise_query + semantic_query, so
        model_validate with two fields SUCCEEDS (no failure) — test will FAIL.
        After bonus_query is added as required, validation will raise — PASS.
        """
        with pytest.raises(ValidationError):
            SearchQueries.model_validate(
                {
                    "precise_query": "Python Django PostgreSQL senior backend",
                    "semantic_query": {"profile": "Experienced backend engineer building REST APIs"},
                }
            )

    def test_valid_three_field_creation(self):
        """GREEN: all three fields provided — must create without error."""
        q = SearchQueries.model_validate(
            {
                "precise_query": "Python Django PostgreSQL senior backend",
                "semantic_query": {"profile": "Experienced backend engineer building REST APIs"},
                "bonus_query": "AWS Docker CI/CD Kubernetes certifications",
            }
        )
        assert q.precise_query == "Python Django PostgreSQL senior backend"
        assert q.semantic_query.profile == "Experienced backend engineer building REST APIs"
        assert q.bonus_query == "AWS Docker CI/CD Kubernetes certifications"

    # ── Triangulation: regression guards for existing fields ─────────────

    def test_missing_precise_query_raises(self):
        """Regression: precise_query remains required after tri-query change."""
        with pytest.raises(ValidationError):
            SearchQueries.model_validate(
                {
                    "semantic_query": {"profile": "backend engineer"},
                    "bonus_query": "AWS Docker",
                }
            )

    def test_missing_semantic_query_raises(self):
        """Regression: semantic_query remains required."""
        with pytest.raises(ValidationError):
            SearchQueries.model_validate(
                {
                    "precise_query": "python backend",
                    "bonus_query": "AWS Docker",
                }
            )

    def test_all_three_queries_have_different_values(self):
        """Smoke: the three query fields carry distinct content."""
        q = SearchQueries(
            precise_query="exact keywords",
            semantic_query=HypotheticalCV(profile="profile description"),
            bonus_query="nice-to-have skills",
        )
        assert q.precise_query != q.semantic_query.to_document()
        assert q.semantic_query.to_document() != q.bonus_query
        assert q.precise_query != q.bonus_query

    def test_semantic_query_description_reflects_hyde_hypothetical_cv(self):
        """semantic_query Field description must reflect the HyDE hypothetical CV contract.

        The create_queries_agent prompt generates semantic_query as a hypothetical CV of
        the ideal candidate (HyDE), embedded as a pseudo-document and matched
        document-to-document against real CVs. The Field description must match this
        contract, not the old cleaned-offer framing.
        """
        field = SearchQueries.model_fields["semantic_query"]
        desc = (field.description or "").lower()
        assert "hyde" in desc or "hypothetical" in desc, (
            "semantic_query description must reference HyDE / a hypothetical CV — "
            "it is a candidate-space pseudo-document, not cleaned offer text."
        )
        assert "condensed version of the offer" not in desc, (
            "semantic_query description must NOT describe cleaned/condensed offer text; "
            "that is the retired contract."
        )


# ══════════════════════════════════════════════════════════════════════════
# Phase 1.1 — CandidateList.query_source must NOT admit "bonus" as a value
# Bonus evaluation must NEVER widen the retrieval pool.
# ══════════════════════════════════════════════════════════════════════════


class TestCandidateListQuerySourceGuard:
    """query_source literal set stays {precise, semantic} — no bonus branch."""

    def test_bonus_source_rejected(self):
        """Spec invariant: bonus_query MUST NOT produce a CandidateList.

        This test verifies that 'bonus' is NOT a valid query_source — the
        retrieval pool can only be widened by precise or semantic queries.
        """
        with pytest.raises(ValidationError):
            CandidateList.model_validate(
                {
                    "candidates": [],
                    "query_source": "bonus",
                    "query_used": "AWS Docker CI/CD",
                    "total_found": 0,
                }
            )

    def test_precise_source_accepted(self):
        """Regression: 'precise' remains a valid query_source."""
        cl = CandidateList.model_validate(
            {
                "candidates": [],
                "query_source": "precise",
                "query_used": "python backend",
                "total_found": 0,
            }
        )
        assert cl.query_source == "precise"

    def test_semantic_source_accepted(self):
        """Regression: 'semantic' remains a valid query_source."""
        cl = CandidateList.model_validate(
            {
                "candidates": [],
                "query_source": "semantic",
                "query_used": "backend engineer profile",
                "total_found": 0,
            }
        )
        assert cl.query_source == "semantic"

    def test_arbitrary_source_rejected(self):
        """Sanity: random string is also rejected (literal enforcement)."""
        with pytest.raises(ValidationError):
            CandidateList.model_validate(
                {
                    "candidates": [],
                    "query_source": "unknown",
                    "query_used": "x",
                    "total_found": 0,
                }
            )


class TestBonusAuditModels:
    """Audit models must expose the full before/after bonus trace contract."""

    def test_bonus_audit_entry_requires_all_fields(self):
        """Approval update: audit entry is not valid without required zone/rank fields."""
        with pytest.raises(ValidationError):
            BonusAuditEntry.model_validate(
                {
                    "candidate_id": 7,
                    "rank_before": 1,
                    "score_before": 0.92,
                }
            )

    def test_bonus_audit_entry_accepts_zone_and_sparse_fields(self):
        """Zone audit entry must persist zone_id and sparse_score for auditability.

        bonus_tokens_matched has been removed — sparse_score is the authoritative
        signal that explains intra-zone reordering decisions.
        """
        entry = BonusAuditEntry.model_validate(
            {
                "candidate_id": 7,
                "zone_id": 1,
                "rank_before": 1,
                "score_before": 0.92,
                "rank_after": 1,
            }
        )

        assert entry.candidate_id == 7
        assert entry.zone_id == 1
        assert entry.sparse_score == pytest.approx(0.0)  # default when not supplied

    def test_bonus_audit_report_requires_metadata_and_entries(self):
        """Approval update: report must carry query, epsilon, zones, reorder count, entries."""
        with pytest.raises(ValidationError):
            BonusAuditReport.model_validate({"bonus_query": "AWS Docker"})

    def test_bonus_audit_report_round_trips_zone_payload(self):
        """Approval update: full zone-based report payload must validate correctly."""
        report = BonusAuditReport.model_validate(
            {
                "bonus_query": "AWS Docker",
                "epsilon": 0.02,
                "zones_formed": 1,
                "max_sparse_score": 4.82,
                "candidates_reordered": 1,
                "entries": [
                    {
                        "candidate_id": 7,
                        "zone_id": 1,
                        "rank_before": 2,
                        "score_before": 0.91,
                        "sparse_score": 4.82,
                        "rank_after": 1,
                    }
                ],
            }
        )

        assert report.bonus_query == "AWS Docker"
        assert report.candidates_reordered == 1
        assert report.entries[0].rank_before == 2
        assert report.entries[0].rank_after == 1

    # ── RED: sparse bonus audit fields ──────────────────────────────────────

    def test_bonus_audit_entry_has_sparse_score_field(self):
        """RED → GREEN: BonusAuditEntry must expose raw BM25 score per candidate."""
        assert "sparse_score" in BonusAuditEntry.model_fields, (
            "BonusAuditEntry is missing sparse_score field — "
            "required for BM25 sparse retrieval audit trail"
        )

    def test_bonus_audit_report_has_max_sparse_score_field(self):
        """RED → GREEN: BonusAuditReport must expose the normalization denominator."""
        assert "max_sparse_score" in BonusAuditReport.model_fields, (
            "BonusAuditReport is missing max_sparse_score field — "
            "required to verify normalization correctness"
        )

    def test_bonus_audit_report_has_bonus_method_field(self):
        """RED → GREEN: BonusAuditReport must identify the scoring mechanism used."""
        assert "bonus_method" in BonusAuditReport.model_fields, (
            "BonusAuditReport is missing bonus_method field — "
            "required to distinguish sparse_retrieval from legacy heuristic"
        )

    def test_bonus_audit_report_sparse_fields_complete_round_trip(self):
        """Approval update: zone-based report round-trip with sparse fields."""
        report = BonusAuditReport.model_validate(
            {
                "bonus_query": "AWS Docker",
                "epsilon": 0.02,
                "zones_formed": 2,
                "max_sparse_score": 4.82,
                "bonus_method": "tie_zone_rerank",
                "candidates_reordered": 1,
                "entries": [
                    {
                        "candidate_id": 7,
                        "zone_id": 1,
                        "rank_before": 2,
                        "score_before": 0.92,
                        "sparse_score": 4.82,
                        "rank_after": 1,
                    },
                    {
                        "candidate_id": 3,
                        "zone_id": 1,
                        "rank_before": 1,
                        "score_before": 0.93,
                        "sparse_score": 0.0,
                        "rank_after": 2,
                    },
                ],
            }
        )

        assert report.bonus_method == "tie_zone_rerank"
        assert report.max_sparse_score == pytest.approx(4.82)
        assert report.entries[0].sparse_score == pytest.approx(4.82)
        assert report.entries[1].sparse_score == pytest.approx(0.0)
        assert report.candidates_reordered == 1


# ══════════════════════════════════════════════════════════════════════════
# RED: Tie-zone reranking schema contract
#
# These tests FAIL against the current additive bonus schema (has cap_ratio,
# max_bonus_applied, bonus_delta, score_after; lacks zone_id, epsilon,
# zones_formed).  They PASS only after schemas.py is updated for zone-based
# audit data.
# ══════════════════════════════════════════════════════════════════════════


class TestZoneBasedAuditSchema:
    """BonusAuditEntry and BonusAuditReport must carry zone-based audit fields."""

    # ── New required fields ──────────────────────────────────────────────

    def test_bonus_audit_entry_has_zone_id_field(self):
        """RED → GREEN: each audit entry must record the zone the candidate belongs to."""
        assert "zone_id" in BonusAuditEntry.model_fields, (
            "BonusAuditEntry is missing zone_id field — "
            "required to identify the tie zone for each candidate"
        )

    def test_bonus_audit_report_has_epsilon_field(self):
        """RED → GREEN: BonusAuditReport must expose the zone formation threshold."""
        assert "epsilon" in BonusAuditReport.model_fields, (
            "BonusAuditReport is missing epsilon field — "
            "required to document the score-delta threshold used for zone formation"
        )

    def test_bonus_audit_report_has_zones_formed_field(self):
        """RED → GREEN: BonusAuditReport must report how many zones were detected."""
        assert "zones_formed" in BonusAuditReport.model_fields, (
            "BonusAuditReport is missing zones_formed field — "
            "required to verify zone formation correctness"
        )

    # ── Removed additive fields ──────────────────────────────────────────

    def test_bonus_audit_entry_has_no_bonus_delta(self):
        """RED → GREEN: bonus_delta removed — cross-encoder scores not mutated."""
        assert "bonus_delta" not in BonusAuditEntry.model_fields, (
            "BonusAuditEntry still has bonus_delta — "
            "tie-zone reranking preserves scores; bonus_delta must be removed"
        )

    def test_bonus_audit_entry_has_no_score_after(self):
        """RED → GREEN: score_after removed — cross-encoder score never changes."""
        assert "score_after" not in BonusAuditEntry.model_fields, (
            "BonusAuditEntry still has score_after — "
            "must be removed since scores are immutable in zone reranking"
        )

    def test_bonus_audit_report_has_no_cap_ratio(self):
        """RED → GREEN: cap_ratio removed — no additive boost in tie-zone model."""
        assert "cap_ratio" not in BonusAuditReport.model_fields, (
            "BonusAuditReport still has cap_ratio — "
            "must be removed since there is no additive bonus in zone reranking"
        )

    def test_bonus_audit_report_has_no_max_bonus_applied(self):
        """RED → GREEN: max_bonus_applied removed — no additive boost in zone model."""
        assert "max_bonus_applied" not in BonusAuditReport.model_fields, (
            "BonusAuditReport still has max_bonus_applied — "
            "must be removed since there is no additive bonus"
        )

    def test_bonus_audit_entry_has_no_bonus_tokens_matched(self):
        """RED → GREEN: bonus_tokens_matched removed — it does not reflect the sparse tie-zone mechanism.

        The tie-zone reranking uses raw BM25 sparse_score to reorder candidates within
        a zone.  Token overlap (bonus_tokens_matched) is a heuristic that pre-dates
        sparse retrieval and is no longer meaningful or accurate.  Keeping it in the
        audit would mislead consumers into thinking it explains the reranking decision.
        """
        assert "bonus_tokens_matched" not in BonusAuditEntry.model_fields, (
            "BonusAuditEntry still has bonus_tokens_matched — "
            "must be removed because it does not reflect the actual sparse tie-zone "
            "reranking mechanism (use sparse_score instead)"
        )

    # ── Zone audit round-trip ────────────────────────────────────────────

    def test_zone_audit_entry_round_trip(self):
        """A complete zone-based entry must validate without bonus_delta/score_after/bonus_tokens_matched."""
        entry = BonusAuditEntry.model_validate(
            {
                "candidate_id": 7,
                "zone_id": 1,
                "rank_before": 2,
                "score_before": 0.91,
                "sparse_score": 4.82,
                "rank_after": 1,
            }
        )
        assert entry.zone_id == 1
        assert entry.score_before == pytest.approx(0.91)
        assert entry.sparse_score == pytest.approx(4.82)

    def test_zone_audit_report_round_trip(self):
        """Full zone-based audit payload must validate and round-trip."""
        report = BonusAuditReport.model_validate(
            {
                "bonus_query": "AWS Docker",
                "epsilon": 0.02,
                "zones_formed": 2,
                "max_sparse_score": 4.82,
                "bonus_method": "tie_zone_rerank",
                "candidates_reordered": 1,
                "entries": [
                    {
                        "candidate_id": 7,
                        "zone_id": 1,
                        "rank_before": 2,
                        "score_before": 0.91,
                        "sparse_score": 4.82,
                        "rank_after": 1,
                    },
                    {
                        "candidate_id": 3,
                        "zone_id": 1,
                        "rank_before": 1,
                        "score_before": 0.92,
                        "sparse_score": 0.0,
                        "rank_after": 2,
                    },
                ],
            }
        )
        assert report.epsilon == pytest.approx(0.02)
        assert report.zones_formed == 2
        assert report.bonus_method == "tie_zone_rerank"
        assert report.entries[0].zone_id == 1
        assert report.entries[1].sparse_score == pytest.approx(0.0)

    def test_zone_audit_bonus_method_default_is_tie_zone_rerank(self):
        """bonus_method default value must be 'tie_zone_rerank'."""
        report = BonusAuditReport.model_validate(
            {
                "bonus_query": "AWS",
                "epsilon": 0.02,
                "zones_formed": 1,
                "candidates_reordered": 0,
                "entries": [],
            }
        )
        assert report.bonus_method == "tie_zone_rerank"


# ══════════════════════════════════════════════════════════════════════════
# HyDE — HypotheticalCV.to_document() must mirror the ingest CV document format
# (indexing.candidate.Candidate.to_document): profile line first, then
# Location/Skills/Experience/Studies/Extras with the SAME separators, and empty
# fields omitted so ungrounded data never leaks a dangling label.
# ══════════════════════════════════════════════════════════════════════════


class TestHypotheticalCVToDocument:
    def test_full_cv_mirrors_ingest_labels_and_separators(self):
        cv = HypotheticalCV(
            profile="Backend developer with experience in distributed services.",
            location="Madrid",
            skills=["Python", "Django", "PostgreSQL"],
            experience=["Built REST APIs", "Owned data models"],
            studies=["Computer Science degree"],
        )
        assert cv.to_document() == (
            "Backend developer with experience in distributed services.\n"
            "Location: Madrid\n"
            "Skills: Python, Django, PostgreSQL\n"
            "Experience: Built REST APIs; Owned data models\n"
            "Studies: Computer Science degree"
        )

    def test_empty_location_omits_the_location_line(self):
        cv = HypotheticalCV(
            profile="Backend developer.",
            location="",
            skills=["Go"],
        )
        doc = cv.to_document()
        assert "Location:" not in doc
        assert doc == "Backend developer.\nSkills: Go"

    def test_empty_cv_yields_empty_document(self):
        assert HypotheticalCV().to_document() == ""
