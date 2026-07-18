"""Reciprocal Rank Fusion (RRF) for merging multiple ranked candidate lists.

This module owns the score-fusion logic — combining rank-based signals from
different retrieval strategies (dense, sparse, hybrid) into a single ordered
list suitable for downstream reranking.
"""

from .candidate import CandidateResult

RRF_K: int = 60
RRF_TOP_K: int = 10


def fuse_rrf(
    ranked_lists: list[list[tuple[int, float, "CandidateResult"]]],
    *,
    k: int = RRF_K,
    top_k: int = RRF_TOP_K,
) -> list[CandidateResult]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    Each input list contains (candidate_id, raw_score, CandidateResult) tuples
    ordered by descending relevance.  Fusion is rank-based — raw scores from
    different retrievers are NOT comparable and are intentionally ignored for
    fusion.

    Args:
        ranked_lists: One list per retrieval branch.  Each element is a tuple
            of (id, raw_score, CandidateResult).
        k:     RRF smoothing constant (default 60).
        top_k: Maximum candidates to return after fusion.

    Returns:
        Deduplicated candidates ordered by fused RRF score (descending).
    """
    fused_scores: dict[int, float] = {}
    best_candidate: dict[int, CandidateResult] = {}

    for ranked_list in ranked_lists:
        for rank, (cid, raw_score, candidate) in enumerate(ranked_list, start=1):
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (k + rank)

            existing = best_candidate.get(cid)
            if existing is None or raw_score > existing.score:
                best_candidate[cid] = candidate

    return sorted(
        best_candidate.values(),
        key=lambda c: fused_scores[c.id],
        reverse=True,
    )[:top_k]
