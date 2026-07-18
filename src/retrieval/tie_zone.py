"""Tie-zone formation and intra-zone reordering by secondary signal.

A tie zone groups adjacent candidates whose cross-encoder scores differ by at
most ``epsilon``.  Within a zone, ordering is determined by a secondary signal
(e.g., sparse BM25 score) — cross-encoder scores are NEVER mutated.

Design invariants:
- Candidates in different zones never cross zone boundaries.
- A zone of size 1 is valid and returned unchanged.
- The secondary signal only breaks ties; it cannot promote a candidate
  above a higher-scoring zone.
"""

from .candidate import CandidateResult

DEFAULT_EPSILON: float = 0.02


def form_zones(
    candidates: list[CandidateResult],
    *,
    epsilon: float = DEFAULT_EPSILON,
) -> list[list[CandidateResult]]:
    """Group adjacent candidates into tie zones by score proximity.

    Candidates MUST be sorted in descending score order (as produced by the
    cross-encoder reranker).  Two consecutive candidates enter the same zone
    when their score delta is at most ``epsilon``; a larger gap opens a new zone.

    Args:
        candidates: Reranked candidates, descending by cross-encoder score.
        epsilon:    Maximum score delta to remain in the same zone.

    Returns:
        List of zones (highest to lowest score band), each zone being a list
        of CandidateResult objects.
    """
    if not candidates:
        return []

    zones: list[list[CandidateResult]] = []
    current_zone: list[CandidateResult] = [candidates[0]]

    for i in range(1, len(candidates)):
        delta = candidates[i - 1].score - candidates[i].score
        if delta <= epsilon + 1e-9:  # IEEE-754 float tolerance
            current_zone.append(candidates[i])
        else:
            zones.append(current_zone)
            current_zone = [candidates[i]]

    zones.append(current_zone)
    return zones


def reorder_zone_by_sparse(
    zone: list[CandidateResult],
    sparse_scores: dict[int, float],
) -> list[CandidateResult]:
    """Reorder candidates within a single tie zone by descending sparse score.

    Candidates absent from ``sparse_scores`` receive an implicit score of 0.0
    and rank last within the zone.  Cross-encoder scores are not touched.

    Args:
        zone:          Tie-zone members (any order on entry is fine).
        sparse_scores: Mapping {candidate_id: raw_BM25_score}.

    Returns:
        Zone members sorted descending by sparse score.
    """
    return sorted(
        zone,
        key=lambda c: sparse_scores.get(c.id, 0.0),
        reverse=True,
    )
