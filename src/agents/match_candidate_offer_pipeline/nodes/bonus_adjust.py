"""ADK node: tie-zone reranking using sparse BM25 as secondary signal."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from google.adk import Event

from retrieval.candidate import CandidateResult
from retrieval.pipeline import RetrievalPipeline
from retrieval.tie_zone import DEFAULT_EPSILON, form_zones, reorder_zone_by_sparse

from ..schemas import (
    BonusAuditEntry,
    BonusAuditReport,
    Candidate,
)


def _retrieve_sparse(
    query: str,
    candidate_ids: list[int],
    limit: int = 20,
) -> list[CandidateResult]:
    """Execute sparse-only retrieval (BM25) for a single query.

    Used as secondary signal for tie-zone reordering — NOT for primary ranking.
    """
    pipeline = RetrievalPipeline()
    return pipeline.run_only_sparse(
        query=query,
        candidate_ids=candidate_ids,
        limit_hybrid_search=limit,
    )


def _build_bonus_audit(
    reranked: list[Candidate],
    best_candidates: list[Candidate],
    bonus_query: str,
    epsilon: float,
    zones_formed: int,
    sparse_score_map: dict[int, float] | None = None,
    max_sparse_score: float = 0.0,
    zone_map: dict[int, int] | None = None,
) -> BonusAuditReport:
    """Build zone-based audit trail from reranked input and final output."""
    if sparse_score_map is None:
        sparse_score_map = {}
    if zone_map is None:
        zone_map = {}

    before_by_id = {c.id: c for c in reranked}
    rank_before = {c.id: idx for idx, c in enumerate(reranked, start=1)}

    entries: list[BonusAuditEntry] = []
    candidates_reordered = 0

    for rank_after, candidate in enumerate(best_candidates, start=1):
        original_rank = rank_before[candidate.id]
        if original_rank != rank_after:
            candidates_reordered += 1
        original = before_by_id[candidate.id]
        entries.append(
            BonusAuditEntry(
                candidate_id=candidate.id,
                zone_id=zone_map.get(candidate.id, 0),
                rank_before=original_rank,
                score_before=round(original.score, 4),
                sparse_score=round(sparse_score_map.get(candidate.id, 0.0), 6),
                rank_after=rank_after,
            )
        )

    return BonusAuditReport(
        bonus_query=bonus_query,
        epsilon=epsilon,
        zones_formed=zones_formed,
        max_sparse_score=round(max_sparse_score, 6),
        bonus_method="tie_zone_rerank",
        candidates_reordered=candidates_reordered,
        entries=entries,
    )


async def bonus_adjust_node(
    node_input: list[Candidate],
    bonus_query: str,
) -> Event:
    """ADK node: tie-zone reranking using sparse BM25 as secondary signal.

    Groups reranked candidates into tie zones (adjacent score delta <= epsilon).
    Within each zone, reorders by sparse retrieval score.  Cross-encoder scores
    are NEVER mutated — only intra-zone ordering may change.
    """
    epsilon = DEFAULT_EPSILON

    if not node_input:
        empty_audit = BonusAuditReport(
            bonus_query=bonus_query,
            epsilon=epsilon,
            zones_formed=0,
            max_sparse_score=0.0,
            bonus_method="tie_zone_rerank",
            candidates_reordered=0,
            entries=[],
        )
        return Event(
            output=[],
            state={
                "best_candidates": [],
                "best_candidates_total": 0,
                "bonus_audit": empty_audit.model_dump(),
            },
        )

    # Convert agent schemas to retrieval DTOs
    reranked_results = [
        CandidateResult(
            id=c.id,
            score=c.score,
            raw_text=c.cv,
            skills=c.skills,
            location=c.location,
        )
        for c in node_input
    ]

    # Form tie zones by adjacent cross-encoder score delta
    zones = form_zones(reranked_results, epsilon=epsilon)

    # Single sparse retrieval over all reranked IDs
    top_n_ids = [c.id for c in reranked_results]
    sparse_results = _retrieve_sparse(bonus_query, top_n_ids, len(top_n_ids))
    sparse_score_map: dict[int, float] = {r.id: r.score for r in sparse_results}
    max_sparse_score = max(sparse_score_map.values(), default=0.0)

    # Reorder within each zone; build zone membership map
    reordered_zones: list[list[CandidateResult]] = []
    zone_map: dict[int, int] = {}
    for zone_idx, zone in enumerate(zones, start=1):
        reordered = reorder_zone_by_sparse(zone, sparse_score_map)
        reordered_zones.append(reordered)
        for c in reordered:
            zone_map[c.id] = zone_idx

    # Flatten zones back to single ordered list
    best_results = [c for zone in reordered_zones for c in zone]

    best_candidates = [
        Candidate(
            id=c.id,
            score=round(c.score, 4),
            skills=c.skills,
            location=c.location,
            cv=c.raw_text,
        )
        for c in best_results
    ]

    audit = _build_bonus_audit(
        node_input,
        best_candidates,
        bonus_query,
        epsilon=epsilon,
        zones_formed=len(zones),
        sparse_score_map=sparse_score_map,
        max_sparse_score=max_sparse_score,
        zone_map=zone_map,
    )

    return Event(
        output=best_candidates,
        state={
            "best_candidates": [c.model_dump() for c in best_candidates],
            "best_candidates_total": len(best_candidates),
            "bonus_audit": audit.model_dump(),
        },
    )
