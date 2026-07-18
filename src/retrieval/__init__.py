"""Retrieval package — candidate search, fusion, and ranking.

Public API:
    CandidateResult    — DTO for a single retrieval result
    RetrievalPipeline  — orchestrates hybrid search + reranking
    fuse_rrf           — Reciprocal Rank Fusion across multiple ranked lists
    form_zones         — tie-zone grouping by score proximity
    reorder_zone_by_sparse — intra-zone reordering by BM25 signal
"""

from .candidate import CandidateResult
from .fusion import fuse_rrf
from .pipeline import RetrievalPipeline
from .tie_zone import DEFAULT_EPSILON, form_zones, reorder_zone_by_sparse

__all__ = [
    "CandidateResult",
    "RetrievalPipeline",
    "fuse_rrf",
    "form_zones",
    "reorder_zone_by_sparse",
    "DEFAULT_EPSILON",
]
