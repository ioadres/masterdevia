"""ADK node: RRF merge + cross-encoder reranking."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from google.adk import Event

from retrieval.candidate import CandidateResult
from retrieval.fusion import fuse_rrf
from retrieval.pipeline import RetrievalPipeline

from ..schemas import Candidate, CandidateList


def _merge_candidates(candidate_lists: list[CandidateList]) -> list[CandidateResult]:
    """Bridge between agent schemas and retrieval fusion.

    Converts CandidateList schemas to the ranked-tuple format expected by
    ``fuse_rrf`` and returns fused results.
    """
    ranked_lists: list[list[tuple[int, float, CandidateResult]]] = []

    for clist in candidate_lists:
        ranked_lists.append([
            (
                c.id,
                c.score,
                CandidateResult(
                    id=c.id,
                    score=c.score,
                    raw_text=c.cv,
                    skills=c.skills,
                    location=c.location,
                ),
            )
            for c in clist.candidates
        ])

    return fuse_rrf(ranked_lists)


async def rerank_node(
    node_input: list[CandidateList],
    precise_query: str,
) -> Event:
    """ADK node: merge parallel results via RRF and cross-encoder rerank.

    Parameters bound by ADK:
    - node_input:     output from search_parallel_node -> list[CandidateList]
    - precise_query:  from state["precise_query"] — anchor for cross-encoder
    """
    if not node_input:
        return Event(
            output=[],
            state={"reranked_candidates": [], "reranked_total": 0},
        )

    merged = _merge_candidates(node_input)

    if not merged:
        return Event(
            output=[],
            state={"reranked_candidates": [], "reranked_total": 0},
        )

    pipeline = RetrievalPipeline()
    reranked = pipeline.rerank(offer_job=precise_query, candidates=merged, top_k=10)

    reranked_candidates = [
        Candidate(
            id=c.id,
            score=round(c.score, 4),
            skills=c.skills,
            location=c.location,
            cv=c.raw_text,
        )
        for c in reranked
    ]

    return Event(
        output=reranked_candidates,
        state={
            "reranked_candidates": [c.model_dump() for c in reranked_candidates],
            "reranked_total": len(reranked_candidates),
        },
    )
