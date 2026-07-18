"""Unit tests — search.py: zone formation, bonus_adjust_node (tie-zone), search_parallel_node, rerank_node.

RED phase:
  - _apply_bonus_boost tests FAIL because the function does not exist yet.
  - search_parallel_node state tests FAIL because bonus_query is not in state.
  - rerank_node call-order test FAILS because _apply_bonus_boost is not called.

GREEN phase: all tests pass after production code is updated.

Import strategy: same sys.modules pre-mocking as the schema/prompt tests.
CandidateResult is imported DIRECTLY from retrieval.candidate (no heavy deps).
RetrievalPipeline is kept as a MagicMock from the pre-mock step; individual
tests further control it via unittest.mock.patch.
"""
import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

# ── Pre-mock heavy dependencies ────────────────────────────────────────────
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

# ── Safe real imports ───────────────────────────────────────────────────────
import pytest
from retrieval.candidate import CandidateResult  # pure dataclass — no API keys

from match_candidate_offer_pipeline.schemas import CandidateList, HypotheticalCV, SearchQueries
from match_candidate_offer_pipeline.nodes.search import (
    _search_parallel,
    search_parallel_node,
)
from match_candidate_offer_pipeline.nodes.rerank import rerank_node
from match_candidate_offer_pipeline.nodes.bonus_adjust import bonus_adjust_node
from retrieval.tie_zone import form_zones, reorder_zone_by_sparse


# ── Helpers ────────────────────────────────────────────────────────────────


def _run(coro):
    """Run an async coroutine synchronously (same pattern as test_run_agent.py)."""
    return asyncio.run(coro)


def _make_candidate(id: int, score: float, skills: list[str]) -> CandidateResult:
    """Build a minimal CandidateResult for pure function tests."""
    return CandidateResult(id=id, score=score, raw_text="cv text", skills=skills)


def _make_candidate_list(
    source: str, candidates: list[CandidateResult]
) -> CandidateList:
    return CandidateList(
        candidates=[
            __import__(
                "match_candidate_offer_pipeline.schemas", fromlist=["Candidate"]
            ).Candidate(
                id=c.id,
                score=round(c.score, 4),
                skills=c.skills,
                location=c.location,
                cv=c.raw_text,
            )
            for c in candidates
        ],
        query_source=source,
        query_used="test query",
        total_found=len(candidates),
    )


# ══════════════════════════════════════════════════════════════════════════
# Phase 2.2 — Zone-based pure function tests
#
# After tie-zone refactor: _form_zones(candidates, epsilon) groups adjacent
# candidates into tie zones.  _reorder_zone_by_sparse(zone, sparse_score_map)
# reorders within a zone without mutating cross-encoder scores.
# Tests use sparse_score_map directly — no I/O, no mocking needed.
# ══════════════════════════════════════════════════════════════════════════


class TestFormZonesEmpty:
    """_form_zones with empty input must return empty list immediately."""

    def test_empty_list_returns_empty(self):
        """Spec: empty candidate pool produces no zones (no crash)."""
        result = form_zones([], epsilon=0.02)
        assert result == []


class TestFormZonesNoGap:
    """When all adjacent deltas <= epsilon, all candidates form one zone."""

    def test_all_within_epsilon_forms_single_zone(self):
        """Spec: tight cluster → single zone; order within zone preserved."""

        candidates = [
            _make_candidate(1, 0.20, ["Python"]),
            _make_candidate(2, 0.18, ["React"]),   # delta = 0.02 <= epsilon
            _make_candidate(3, 0.16, ["Java"]),    # delta = 0.02 <= epsilon
        ]
        zones = form_zones(candidates, epsilon=0.02)
        assert len(zones) == 1
        assert [c.id for c in zones[0]] == [1, 2, 3]

    def test_single_candidate_forms_one_zone(self):
        """A single candidate must form exactly one zone of size 1."""

        candidates = [_make_candidate(1, 0.20, ["Python"])]
        zones = form_zones(candidates, epsilon=0.02)
        assert len(zones) == 1
        assert len(zones[0]) == 1


class TestFormZonesWithGap:
    """A delta > epsilon must split candidates into separate zones."""

    def test_large_gap_creates_two_zones(self):
        """Spec: candidates separated by large delta must be in different zones."""

        candidates = [
            _make_candidate(1, 0.90, ["Python"]),
            _make_candidate(2, 0.50, ["Java"]),    # delta = 0.40 > 0.02 → new zone
        ]
        zones = form_zones(candidates, epsilon=0.02)
        assert len(zones) == 2
        assert zones[0][0].id == 1
        assert zones[1][0].id == 2

    def test_mixed_deltas_produces_correct_zone_assignments(self):
        """Tied pair followed by outlier → first zone [1,2], second zone [3]."""

        candidates = [
            _make_candidate(1, 0.90, ["A"]),
            _make_candidate(2, 0.89, ["B"]),  # delta = 0.01 <= 0.02 → same zone
            _make_candidate(3, 0.50, ["C"]),  # delta = 0.39 > 0.02 → new zone
        ]
        zones = form_zones(candidates, epsilon=0.02)
        assert len(zones) == 2
        assert {c.id for c in zones[0]} == {1, 2}
        assert {c.id for c in zones[1]} == {3}


class TestReorderZoneBySparse:
    """reorder_zone_by_sparse must reorder by sparse score without mutating scores."""

    def test_higher_sparse_score_ranks_first(self):
        """Candidate with higher sparse score must rank first after reorder."""


        zone = [
            _make_candidate(1, 0.90, ["Python"]),
            _make_candidate(2, 0.90, ["Python", "Docker"]),
        ]
        sparse_map = {1: 0.5, 2: 3.0}
        result = reorder_zone_by_sparse(zone, sparse_map)
        assert result[0].id == 2, "Higher sparse score must rank first"
        assert result[1].id == 1

    def test_cross_encoder_scores_not_mutated(self):
        """Candidate cross-encoder scores must remain unchanged after zone reorder."""


        zone = [
            _make_candidate(1, 0.90, ["Python"]),
            _make_candidate(2, 0.88, ["Java"]),
        ]
        sparse_map = {2: 5.0, 1: 1.0}
        result = reorder_zone_by_sparse(zone, sparse_map)
        # id=2 wins the zone but scores must not be mutated
        assert result[0].id == 2
        assert result[0].score == pytest.approx(0.88, abs=1e-9), (
            "Cross-encoder score must not be mutated during zone reorder"
        )
        assert result[1].score == pytest.approx(0.90, abs=1e-9)

    def test_absent_candidate_gets_zero_sparse_score(self):
        """Candidates absent from sparse_score_map receive implicit score 0.0."""


        zone = [
            _make_candidate(1, 0.90, ["A"]),
            _make_candidate(2, 0.90, ["B"]),  # not in sparse map → 0.0
        ]
        sparse_map = {1: 2.0}
        result = reorder_zone_by_sparse(zone, sparse_map)
        assert result[0].id == 1, "Candidate with sparse hit must rank first"
        assert result[1].id == 2


# ══════════════════════════════════════════════════════════════════════════
# Phase 2.1 — search_parallel_node state contract
# ══════════════════════════════════════════════════════════════════════════

_QUERIES = SearchQueries(
    precise_query="Python Django PostgreSQL senior",
    semantic_query=HypotheticalCV(profile="Experienced backend engineer building REST APIs"),
    bonus_query="AWS Docker Kubernetes certifications",
)

_EMPTY_PRECISE = _make_candidate_list("precise", [])
_EMPTY_SEMANTIC = _make_candidate_list("semantic", [])


class TestSearchParallelNodeState:
    """search_parallel_node must forward bonus_query into state for rerank_node."""

    def test_state_includes_bonus_query_key(self):
        """RED → GREEN: 'bonus_query' must appear in the Event state dict."""
        captured_state: dict = {}

        def _capturing_event(**kwargs):
            captured_state.update(kwargs.get("state") or {})
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.search.Event",
            side_effect=_capturing_event,
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.search._search_parallel",
                new_callable=AsyncMock,
                return_value=[_EMPTY_PRECISE, _EMPTY_SEMANTIC],
            ):
                _run(search_parallel_node(_QUERIES, [1, 2, 3]))

        assert "bonus_query" in captured_state, (
            "search_parallel_node must store bonus_query in state so ADK can "
            "bind it as a parameter in rerank_node"
        )
        assert captured_state["bonus_query"] == _QUERIES.bonus_query

    def test_state_includes_precise_query_key(self):
        """Regression: precise_query must remain in state (rerank anchor)."""
        captured_state: dict = {}

        def _capturing_event(**kwargs):
            captured_state.update(kwargs.get("state") or {})
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.search.Event",
            side_effect=_capturing_event,
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.search._search_parallel",
                new_callable=AsyncMock,
                return_value=[_EMPTY_PRECISE, _EMPTY_SEMANTIC],
            ):
                _run(search_parallel_node(_QUERIES, [1, 2, 3]))

        assert "precise_query" in captured_state
        assert captured_state["precise_query"] == _QUERIES.precise_query

    def test_empty_candidate_ids_returns_early_without_search(self):
        """Regression: empty candidateIds must short-circuit without calling pipeline."""
        with patch(
            "match_candidate_offer_pipeline.nodes.search._search_parallel",
            new_callable=AsyncMock,
        ) as mock_parallel:
            _run(search_parallel_node(_QUERIES, []))
            mock_parallel.assert_not_called()


class TestSearchParallelNoBonusBranch:
    """bonus_query must NOT trigger a third search — pool stays 2-way."""

    def test_search_parallel_spawns_exactly_two_futures(self):
        """Spec: exactly two branches — precise (hybrid) + semantic (HyDE dense-only).

        bonus_query must NOT trigger a third search. precise_query goes through
        _retrieve_hybrid; semantic_query (a HyDE hypothetical CV) goes through
        _retrieve_hyde. Each is called exactly once.
        """
        with patch(
            "match_candidate_offer_pipeline.nodes.search._retrieve_hybrid",
            return_value=[],
        ) as mock_hybrid, patch(
            "match_candidate_offer_pipeline.nodes.search._retrieve_hyde",
            return_value=[],
        ) as mock_hyde:
            queries = SearchQueries(
                precise_query="Python senior",
                semantic_query=HypotheticalCV(profile="backend engineer"),
                bonus_query="AWS Docker Kubernetes",  # must NOT trigger a 3rd call
            )
            _run(_search_parallel(queries, [1, 2]))

        assert mock_hybrid.call_count == 1, (
            f"Expected 1 hybrid call (precise), got {mock_hybrid.call_count}"
        )
        assert mock_hyde.call_count == 1, (
            f"Expected 1 HyDE call (semantic), got {mock_hyde.call_count}"
        )
        assert mock_hybrid.call_args_list[0].args[0] == queries.precise_query, (
            "precise_query must be routed through the hybrid branch."
        )
        # The HyDE branch receives the assembled hypothetical-CV document, not the object.
        assert mock_hyde.call_args_list[0].args[0] == queries.semantic_query.to_document(), (
            "semantic_query must be assembled to a document and routed through HyDE."
        )
        called_queries = [
            mock_hybrid.call_args_list[0].args[0],
            mock_hyde.call_args_list[0].args[0],
        ]
        assert queries.bonus_query not in called_queries, (
            "bonus_query must NEVER be passed as a retrieval query"
        )


# ══════════════════════════════════════════════════════════════════════════
# Phase 2.4 — rerank_node call-order regression
# ══════════════════════════════════════════════════════════════════════════


class TestRerankNodeCallOrder:
    """rerank_node must stay pure: RRF merge + cross-encoder only."""

    def test_rerank_node_emits_pure_rerank_scores_without_bonus_adjustment(self):
        """RED -> GREEN: rerank_node output/state must mirror cross-encoder scores exactly."""
        from match_candidate_offer_pipeline.schemas import Candidate

        c_no_bonus = Candidate(
            id=1, score=0.9, skills=["Python", "Django"], location="", cv="cv"
        )
        c_with_bonus = Candidate(
            id=2, score=0.9, skills=["Python", "Django", "Kubernetes"], location="", cv="cv"
        )
        node_input = [
            CandidateList(
                candidates=[c_no_bonus, c_with_bonus],  # c1 rank=1, c2 rank=2
                query_source="precise",
                query_used="python backend",
                total_found=2,
            ),
            CandidateList(
                candidates=[c_no_bonus, c_with_bonus],  # c1 rank=1, c2 rank=2
                query_source="semantic",
                query_used="backend engineer",
                total_found=2,
            ),
        ]

        mock_pipeline = MagicMock()
        mock_pipeline.rerank.return_value = [
            CandidateResult(
                id=1,
                score=0.87,
                raw_text="cv",
                skills=["Python", "Django"],
                location="",
            ),
            CandidateResult(
                id=2,
                score=0.87,
                raw_text="cv",
                skills=["Python", "Django", "Kubernetes"],
                location="",
            ),
        ]

        captured_event_output: list = []
        captured_state: dict = {}

        def _capturing_event(output=None, state=None):
            if output is not None:
                captured_event_output.extend(output)
            if state is not None:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.rerank.RetrievalPipeline",
            return_value=mock_pipeline,
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.rerank.Event",
                side_effect=_capturing_event,
            ):
                _run(
                    rerank_node(
                        node_input,
                        precise_query="python backend",
                    )
                )

        mock_pipeline.rerank.assert_called_once()
        assert [c.id for c in captured_event_output] == [1, 2]
        assert [c.score for c in captured_event_output] == [0.87, 0.87]
        assert [c["score"] for c in captured_state["reranked_candidates"]] == [0.87, 0.87]
        assert captured_state["reranked_total"] == 2
        assert "best_candidates" not in captured_state

    def test_rerank_anchored_on_precise_query(self):
        """Spec: pipeline.rerank must always be called with offer_job=precise_query.

        Provides a non-empty CandidateList so _merge_and_dedupe returns non-empty,
        guaranteeing pipeline.rerank is always called — assertion is unconditional.
        """
        from match_candidate_offer_pipeline.schemas import Candidate

        node_input = [
            CandidateList(
                candidates=[
                    Candidate(id=1, score=0.9, skills=["Python"], location="", cv="cv")
                ],
                query_source="precise",
                query_used="python Django PostgreSQL",
                total_found=1,
            )
        ]
        mock_pipeline = MagicMock()
        mock_pipeline.rerank.return_value = [
            CandidateResult(id=1, score=0.9, raw_text="cv", skills=["Python"], location="")
        ]

        with patch(
            "match_candidate_offer_pipeline.nodes.rerank.RetrievalPipeline",
            return_value=mock_pipeline,
        ):
            with patch("match_candidate_offer_pipeline.nodes.rerank.Event"):
                _run(
                    rerank_node(
                        node_input,
                        precise_query="python Django PostgreSQL",
                    )
                )

        # Unconditional: pipeline.rerank must always be called when input is non-empty
        mock_pipeline.rerank.assert_called_once()
        call_kwargs = mock_pipeline.rerank.call_args
        offer_job = (
            call_kwargs.kwargs.get("offer_job")
            or (call_kwargs.args[0] if call_kwargs.args else None)
        )
        assert offer_job == "python Django PostgreSQL", (
            "pipeline.rerank must be anchored on precise_query, not bonus_query"
        )
        assert offer_job != "AWS Docker"


class TestBonusAdjustNode:
    """bonus_adjust_node must own zone-based reranking and audit persistence."""

    def test_bonus_adjust_node_preserves_best_candidates_contract(self):
        """RED -> GREEN: final output key stays best_candidates after bonus step."""
        from match_candidate_offer_pipeline.schemas import Candidate

        reranked = [
            Candidate(id=1, score=0.87, skills=["Python"], location="", cv="cv"),
            Candidate(
                id=2,
                score=0.87,
                skills=["Python", "Kubernetes"],
                location="",
                cv="cv",
            ),
        ]

        captured_output: list = []
        captured_state: dict = {}

        def _event(output=None, state=None):
            if output is not None:
                captured_output.extend(output)
            if state is not None:
                captured_state.update(state)
            return MagicMock()

        # id=2 gets a BM25 sparse hit (same zone since delta=0.00 <= epsilon)
        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[
                CandidateResult(id=2, score=1.0, raw_text="", skills=["Kubernetes"]),
            ],
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
                _run(bonus_adjust_node(reranked, bonus_query="Kubernetes Helm"))

        assert len(captured_output) == 2
        assert captured_output[0].id == 2
        assert captured_state["best_candidates_total"] == 2
        assert len(captured_state["bonus_audit"]["entries"]) == 2

    def test_bonus_adjust_node_builds_zone_audit(self):
        """Audit must prove which candidate moved and why (zone-based)."""
        from match_candidate_offer_pipeline.schemas import Candidate

        reranked = [
            Candidate(id=1, score=0.87, skills=["Python"], location="", cv="cv"),
            Candidate(
                id=2,
                score=0.87,
                skills=["Python", "Kubernetes"],
                location="",
                cv="cv",
            ),
        ]
        captured_state: dict = {}

        def _event(output=None, state=None):
            if state is not None:
                captured_state.update(state)
            return MagicMock()

        # id=2 gets a BM25 sparse hit, id=1 gets none
        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[
                CandidateResult(id=2, score=1.0, raw_text="", skills=["Kubernetes"]),
            ],
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
                _run(bonus_adjust_node(reranked, bonus_query="Kubernetes Helm"))

        audit = captured_state["bonus_audit"]
        assert audit["bonus_query"] == "Kubernetes Helm"
        assert audit["candidates_reordered"] == 2
        entries = {entry["candidate_id"]: entry for entry in audit["entries"]}
        assert entries[1]["rank_before"] == 1
        assert entries[1]["rank_after"] == 2
        # id=1 has no sparse hit — cross-encoder score preserved, not mutated
        assert entries[1]["sparse_score"] == pytest.approx(0.0, abs=1e-9)
        assert entries[2]["rank_before"] == 2
        assert entries[2]["rank_after"] == 1

    def test_bonus_adjust_node_zero_overlap_keeps_original_order(self):
        """Triangulation: no sparse hits → no reordering and all sparse_scores are zero."""
        from match_candidate_offer_pipeline.schemas import Candidate

        reranked = [
            Candidate(id=1, score=0.87, skills=["Python"], location="", cv="cv"),
            Candidate(id=2, score=0.80, skills=["Go"], location="", cv="cv"),
        ]
        captured_state: dict = {}

        def _event(output=None, state=None):
            if state is not None:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[],  # no sparse hits
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
                _run(bonus_adjust_node(reranked, bonus_query="Kubernetes Helm"))

        audit = captured_state["bonus_audit"]
        assert audit["candidates_reordered"] == 0
        assert all(entry["sparse_score"] == pytest.approx(0.0, abs=1e-9) for entry in audit["entries"])
        assert all(entry["rank_before"] == entry["rank_after"] for entry in audit["entries"])


# ══════════════════════════════════════════════════════════════════════════
# Phase 1.2-1.4 — bonus_adjust_node: sparse retrieval contract
#
# RED tests: these FAIL while _apply_bonus_boost uses heuristic token overlap.
# They PASS only after _apply_bonus_boost is replaced with sparse retrieval
# restricted to the reranked candidate IDs via _run_single_search_sparse.
# ══════════════════════════════════════════════════════════════════════════


class TestBonusAdjustNodeSparseRetrieval:
    """bonus_adjust_node must call _run_single_search_sparse with reranked IDs only."""

    def _make_reranked_candidates(self):
        from match_candidate_offer_pipeline.schemas import Candidate

        return [
            Candidate(id=10, score=0.92, skills=["Python", "AWS"], location="", cv="cv"),
            Candidate(id=20, score=0.87, skills=["Java", "Docker"], location="", cv="cv"),
            Candidate(id=30, score=0.80, skills=["Go"], location="", cv="cv"),
        ]

    def test_sparse_search_called_with_only_reranked_ids(self):
        """RED → GREEN: _run_single_search_sparse must receive exactly the reranked IDs."""
        reranked = self._make_reranked_candidates()
        captured_ids: list = []

        def _mock_sparse(query, candidate_ids, limit_hybrid_search=20):
            captured_ids.extend(candidate_ids)
            return []

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            side_effect=_mock_sparse,
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event"):
                _run(bonus_adjust_node(reranked, bonus_query="Kubernetes Helm"))

        expected_ids = {10, 20, 30}
        assert set(captured_ids) == expected_ids, (
            f"sparse search must be restricted to reranked IDs {expected_ids}, "
            f"got {set(captured_ids)}"
        )
        # Must not call with IDs outside the reranked set
        assert all(cid in expected_ids for cid in captured_ids)

    def test_sparse_search_not_called_with_extra_ids(self):
        """Triangulation: no ID outside the reranked pool may enter sparse search."""
        reranked = [
            __import__(
                "match_candidate_offer_pipeline.schemas", fromlist=["Candidate"]
            ).Candidate(id=99, score=0.88, skills=["Python"], location="", cv="cv")
        ]
        captured_ids: list = []

        def _mock_sparse(query, candidate_ids, limit_hybrid_search=20):
            captured_ids.extend(candidate_ids)
            return []

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            side_effect=_mock_sparse,
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event"):
                _run(bonus_adjust_node(reranked, bonus_query="AWS Docker"))

        assert captured_ids == [99], (
            f"sparse search must only include the reranked ID 99, got {captured_ids}"
        )

    def test_audit_contains_sparse_score_per_entry(self):
        """RED → GREEN: each BonusAuditEntry must have the raw BM25 sparse_score."""
        reranked = self._make_reranked_candidates()
        captured_state: dict = {}

        # id=10 gets BM25 score 3.5, id=20 gets 1.2, id=30 gets nothing
        sparse_return = [
            CandidateResult(id=10, score=3.5, raw_text="", skills=[]),
            CandidateResult(id=20, score=1.2, raw_text="", skills=[]),
        ]

        def _event(output=None, state=None):
            if state:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=sparse_return,
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event
            ):
                _run(bonus_adjust_node(reranked, bonus_query="AWS Docker"))

        entries = {e["candidate_id"]: e for e in captured_state["bonus_audit"]["entries"]}
        assert entries[10]["sparse_score"] == pytest.approx(3.5, rel=1e-4), (
            "entry for id=10 must record the raw BM25 score 3.5"
        )
        assert entries[20]["sparse_score"] == pytest.approx(1.2, rel=1e-4), (
            "entry for id=20 must record the raw BM25 score 1.2"
        )
        assert entries[30]["sparse_score"] == pytest.approx(0.0, abs=1e-9), (
            "entry for id=30 (not in sparse results) must have sparse_score 0.0"
        )

    def test_audit_has_max_sparse_score_as_normalization_denominator(self):
        """RED → GREEN: BonusAuditReport.max_sparse_score must equal max BM25 score."""
        reranked = self._make_reranked_candidates()
        captured_state: dict = {}

        sparse_return = [
            CandidateResult(id=10, score=4.8, raw_text="", skills=[]),
            CandidateResult(id=20, score=2.1, raw_text="", skills=[]),
        ]

        def _event(output=None, state=None):
            if state:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=sparse_return,
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event
            ):
                _run(bonus_adjust_node(reranked, bonus_query="AWS Docker"))

        max_sparse = captured_state["bonus_audit"]["max_sparse_score"]
        assert max_sparse == pytest.approx(4.8, rel=1e-4), (
            f"max_sparse_score must be 4.8 (the max BM25 score), got {max_sparse}"
        )

    def test_audit_bonus_method_is_tie_zone_rerank_in_sparse_class(self):
        """Approval update: BonusAuditReport.bonus_method must be 'tie_zone_rerank'."""
        reranked = self._make_reranked_candidates()
        captured_state: dict = {}

        def _event(output=None, state=None):
            if state:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[],
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event
            ):
                _run(bonus_adjust_node(reranked, bonus_query="AWS Docker"))

        method = captured_state["bonus_audit"]["bonus_method"]
        assert method == "tie_zone_rerank", (
            f"bonus_method must be 'tie_zone_rerank', got '{method}'"
        )

    def test_zero_sparse_results_produces_zero_sparse_scores_and_no_reorder(self):
        """Approval update: empty sparse search → no reorder; all sparse_score == 0.0."""
        reranked = self._make_reranked_candidates()
        captured_state: dict = {}

        def _event(output=None, state=None):
            if state:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[],  # no BM25 hits
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event
            ):
                _run(bonus_adjust_node(reranked, bonus_query="Kubernetes Helm"))

        audit = captured_state["bonus_audit"]
        assert audit["candidates_reordered"] == 0, (
            "zero sparse hits must produce zero reordering"
        )
        assert all(
            entry["sparse_score"] == pytest.approx(0.0, abs=1e-9)
            for entry in audit["entries"]
        ), "zero sparse hits must produce zero sparse_score for all candidates"

    def test_zone_scores_never_mutated_even_with_large_sparse_scores(self):
        """Approval update: cross-encoder scores must be preserved even with large BM25 scores."""
        reranked = self._make_reranked_candidates()  # max score = 0.92
        captured_output: list = []

        # Give all candidates high sparse scores
        sparse_return = [
            CandidateResult(id=10, score=100.0, raw_text="", skills=[]),
            CandidateResult(id=20, score=50.0, raw_text="", skills=[]),
            CandidateResult(id=30, score=25.0, raw_text="", skills=[]),
        ]
        original_scores = {10: 0.92, 20: 0.87, 30: 0.80}

        def _event(output=None, state=None):
            if output:
                captured_output.extend(output)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=sparse_return,
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event
            ):
                _run(bonus_adjust_node(reranked, bonus_query="AWS Docker Kubernetes"))

        for c in captured_output:
            expected = original_scores[c.id]
            assert c.score == pytest.approx(expected, abs=1e-4), (
                f"Cross-encoder score for id={c.id} must be {expected}, got {c.score}"
            )

    def test_no_new_candidates_admitted_via_sparse(self):
        """RED → GREEN: output IDs must be a strict subset of reranked IDs."""
        reranked = self._make_reranked_candidates()  # ids: 10, 20, 30
        captured_output: list = []
        captured_state: dict = {}

        # Sparse results include an ID not in reranked — must be ignored
        sparse_return = [
            CandidateResult(id=10, score=3.0, raw_text="", skills=[]),
            CandidateResult(id=99, score=9.9, raw_text="", skills=[]),  # outsider
        ]

        def _event(output=None, state=None):
            if output:
                captured_output.extend(output)
            if state:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=sparse_return,
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event
            ):
                _run(bonus_adjust_node(reranked, bonus_query="AWS Docker"))

        output_ids = {c.id for c in captured_output}
        reranked_ids = {10, 20, 30}
        assert output_ids <= reranked_ids, (
            f"Output contains IDs {output_ids - reranked_ids} that were not in the "
            "reranked pool — no new candidates may be admitted via sparse retrieval"
        )
        assert len(captured_output) == 3, (
            "All 3 reranked candidates must appear in the output"
        )

    def test_higher_sparse_score_candidate_wins_within_zone(self):
        """Approval update: higher BM25 sparse score → ranks first within the tie zone."""
        from match_candidate_offer_pipeline.schemas import Candidate

        # Two equal-score candidates — same zone (delta=0.00 <= epsilon=0.02)
        reranked = [
            Candidate(id=1, score=0.90, skills=["Python"], location="", cv="cv"),
            Candidate(id=2, score=0.90, skills=["Python"], location="", cv="cv"),
        ]
        captured_output: list = []
        captured_state: dict = {}

        # id=2 has 3× the sparse score of id=1
        sparse_return = [
            CandidateResult(id=1, score=1.0, raw_text="", skills=[]),
            CandidateResult(id=2, score=3.0, raw_text="", skills=[]),
        ]

        def _event(output=None, state=None):
            if output:
                captured_output.extend(output)
            if state:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=sparse_return,
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event
            ):
                _run(bonus_adjust_node(reranked, bonus_query="AWS Docker"))

        entries = {e["candidate_id"]: e for e in captured_state["bonus_audit"]["entries"]}
        assert entries[2]["sparse_score"] > entries[1]["sparse_score"], (
            "Candidate with higher BM25 score must have higher sparse_score in audit"
        )
        # id=2 should rank first after zone reorder (higher sparse score within zone)
        assert captured_output[0].id == 2, (
            "Candidate with higher sparse score must rank first within the zone"
        )


# ══════════════════════════════════════════════════════════════════════════
# RED: Tie-zone reranking — _form_zones and zone-based bonus_adjust_node
#
# These tests FAIL while the old additive bonus logic is in place.
# They PASS only after _form_zones + zone-based bonus_adjust_node replace it.
# ══════════════════════════════════════════════════════════════════════════


class TestFormZones:
    """_form_zones must group adjacent candidates into tie zones by score delta <= epsilon."""

    def test_all_adjacent_deltas_le_epsilon_forms_single_zone(self):
        """When all adjacent deltas <= epsilon, all candidates form one zone."""


        candidates = [
            _make_candidate(1, 0.90, ["Python"]),
            _make_candidate(2, 0.89, ["Java"]),   # delta = 0.01 <= 0.02
            _make_candidate(3, 0.88, ["Go"]),     # delta = 0.01 <= 0.02
        ]
        zones = form_zones(candidates, epsilon=0.02)
        assert len(zones) == 1, f"Expected 1 zone, got {len(zones)}"
        assert {c.id for c in zones[0]} == {1, 2, 3}

    def test_large_delta_creates_two_separate_zones(self):
        """A gap larger than epsilon between candidates must produce separate zones."""


        candidates = [
            _make_candidate(1, 0.90, ["Python"]),
            _make_candidate(2, 0.60, ["Java"]),   # delta = 0.30 > 0.02 → new zone
        ]
        zones = form_zones(candidates, epsilon=0.02)
        assert len(zones) == 2, f"Expected 2 zones, got {len(zones)}"
        assert zones[0][0].id == 1
        assert zones[1][0].id == 2

    def test_mixed_deltas_produces_correct_zone_count(self):
        """Three candidates where first two are tied but third is far away → 2 zones."""


        candidates = [
            _make_candidate(1, 0.90, ["A"]),
            _make_candidate(2, 0.89, ["B"]),   # delta = 0.01 <= 0.02 → same zone
            _make_candidate(3, 0.50, ["C"]),   # delta = 0.39 > 0.02 → new zone
        ]
        zones = form_zones(candidates, epsilon=0.02)
        assert len(zones) == 2
        assert {c.id for c in zones[0]} == {1, 2}
        assert {c.id for c in zones[1]} == {3}

    def test_empty_input_returns_empty_list(self):
        """Empty candidate list must return empty zones list."""


        zones = form_zones([], epsilon=0.02)
        assert zones == []

    def test_single_candidate_forms_single_zone(self):
        """A single candidate must form exactly one zone of size 1."""


        candidates = [_make_candidate(1, 0.85, ["Python"])]
        zones = form_zones(candidates, epsilon=0.02)
        assert len(zones) == 1
        assert len(zones[0]) == 1
        assert zones[0][0].id == 1

    def test_exact_epsilon_delta_stays_in_same_zone(self):
        """Adjacent delta exactly equal to epsilon must remain in the same zone."""


        candidates = [
            _make_candidate(1, 0.90, ["A"]),
            _make_candidate(2, 0.88, ["B"]),  # delta = 0.02 == epsilon → same zone
        ]
        zones = form_zones(candidates, epsilon=0.02)
        assert len(zones) == 1, "Delta == epsilon must be within the same zone"
        assert len(zones[0]) == 2


class TestBonusAdjustNodeZoneBehavior:
    """bonus_adjust_node must apply tie-zone reranking: zone-bounded, scores preserved."""

    def test_cross_encoder_scores_preserved_after_zone_rerank(self):
        """RED → GREEN: output candidate scores must equal input cross-encoder scores."""
        from match_candidate_offer_pipeline.schemas import Candidate

        reranked = [
            Candidate(id=1, score=0.90, skills=["Python"], location="", cv="cv"),
            Candidate(id=2, score=0.89, skills=["Java", "Docker"], location="", cv="cv"),
        ]
        captured_output: list = []

        def _event(output=None, state=None):
            if output:
                captured_output.extend(output)
            return MagicMock()

        # id=2 wins the zone by sparse score — but scores must not change
        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[CandidateResult(id=2, score=5.0, raw_text="", skills=[])],
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
                _run(bonus_adjust_node(reranked, bonus_query="Docker Kubernetes"))

        score_map = {c.id: c.score for c in captured_output}
        assert score_map[1] == pytest.approx(0.90, abs=1e-4), (
            "Cross-encoder score for id=1 must not be mutated"
        )
        assert score_map[2] == pytest.approx(0.89, abs=1e-4), (
            "Cross-encoder score for id=2 must not be mutated"
        )

    def test_candidates_in_same_zone_reordered_by_sparse_score(self):
        """Within a tie zone, the candidate with higher sparse score must rank first."""
        from match_candidate_offer_pipeline.schemas import Candidate

        # Both scores close enough to form a single zone (delta = 0.01 <= epsilon=0.02)
        reranked = [
            Candidate(id=1, score=0.90, skills=["Python"], location="", cv="cv"),
            Candidate(id=2, score=0.89, skills=["Python", "Docker"], location="", cv="cv"),
        ]
        captured_output: list = []

        def _event(output=None, state=None):
            if output:
                captured_output.extend(output)
            return MagicMock()

        # id=2 gets a higher sparse score → should rank first within the zone
        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[
                CandidateResult(id=1, score=1.0, raw_text="", skills=[]),
                CandidateResult(id=2, score=4.0, raw_text="", skills=[]),
            ],
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
                _run(bonus_adjust_node(reranked, bonus_query="Docker Kubernetes"))

        assert captured_output[0].id == 2, (
            "Candidate with higher sparse score must rank first within the zone"
        )
        assert captured_output[1].id == 1

    def test_candidates_in_different_zones_never_cross_boundary(self):
        """Candidates separated by a large delta must remain in their original zones."""
        from match_candidate_offer_pipeline.schemas import Candidate

        # id=1 at 0.90, id=2 at 0.50 → delta=0.40 > epsilon → separate zones
        # Even if id=2 has higher sparse score, it cannot overtake id=1
        reranked = [
            Candidate(id=1, score=0.90, skills=["Python"], location="", cv="cv"),
            Candidate(id=2, score=0.50, skills=["Docker"], location="", cv="cv"),
        ]
        captured_output: list = []

        def _event(output=None, state=None):
            if output:
                captured_output.extend(output)
            return MagicMock()

        # id=2 gets a huge sparse score but is in a different zone
        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[
                CandidateResult(id=2, score=100.0, raw_text="", skills=[]),
            ],
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
                _run(bonus_adjust_node(reranked, bonus_query="Docker Kubernetes"))

        assert captured_output[0].id == 1, (
            "Candidate in a higher zone must remain first regardless of sparse score"
        )
        assert captured_output[1].id == 2

    def test_audit_has_zone_id_per_entry(self):
        """RED → GREEN: each BonusAuditEntry must carry the candidate's zone_id."""
        from match_candidate_offer_pipeline.schemas import Candidate

        reranked = [
            Candidate(id=1, score=0.90, skills=["Python"], location="", cv="cv"),
            Candidate(id=2, score=0.89, skills=["Java"], location="", cv="cv"),  # zone 1 (tie)
            Candidate(id=3, score=0.50, skills=["Go"], location="", cv="cv"),    # zone 2 (gap)
        ]
        captured_state: dict = {}

        def _event(output=None, state=None):
            if state:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[],
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
                _run(bonus_adjust_node(reranked, bonus_query="Docker Kubernetes"))

        entries = {e["candidate_id"]: e for e in captured_state["bonus_audit"]["entries"]}
        assert "zone_id" in entries[1], "Each audit entry must have zone_id"
        assert entries[1]["zone_id"] == entries[2]["zone_id"], (
            "Tied candidates (delta <= epsilon) must share the same zone_id"
        )
        assert entries[3]["zone_id"] != entries[1]["zone_id"], (
            "Candidate in a separate zone must have a different zone_id"
        )

    def test_audit_report_has_epsilon_and_zones_formed(self):
        """RED → GREEN: BonusAuditReport must carry epsilon and zones_formed."""
        from match_candidate_offer_pipeline.schemas import Candidate

        reranked = [
            Candidate(id=1, score=0.90, skills=[], location="", cv="cv"),
            Candidate(id=2, score=0.50, skills=[], location="", cv="cv"),  # 2 zones
        ]
        captured_state: dict = {}

        def _event(output=None, state=None):
            if state:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[],
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
                _run(bonus_adjust_node(reranked, bonus_query="AWS Docker"))

        audit = captured_state["bonus_audit"]
        assert "epsilon" in audit, "audit must expose epsilon threshold"
        assert "zones_formed" in audit, "audit must expose zones_formed count"
        assert audit["zones_formed"] == 2, (
            "Two candidates with large score gap must produce 2 zones"
        )

    def test_audit_bonus_method_is_tie_zone_rerank(self):
        """RED → GREEN: BonusAuditReport.bonus_method must be 'tie_zone_rerank'."""
        from match_candidate_offer_pipeline.schemas import Candidate

        reranked = [Candidate(id=1, score=0.88, skills=[], location="", cv="cv")]
        captured_state: dict = {}

        def _event(output=None, state=None):
            if state:
                captured_state.update(state)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.bonus_adjust._retrieve_sparse",
            return_value=[],
        ):
            with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
                _run(bonus_adjust_node(reranked, bonus_query="AWS"))

        assert captured_state["bonus_audit"]["bonus_method"] == "tie_zone_rerank", (
            "bonus_method must be 'tie_zone_rerank' for zone-based reranking"
        )
