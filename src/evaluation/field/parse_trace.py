"""
parse_trace.py — Normalize a raw production trace dict into a FieldTrace.
"""
from __future__ import annotations
from .schema import FieldCandidate, FieldRankingEntry, FieldRunMetadata, FieldTrace


def parse_trace(raw: dict) -> FieldTrace:
    """Parse a raw trace dict into a FieldTrace model.

    Accepts the run_agent trace JSON format:
    {
      "meta": {"testId": ..., "elapsedMs": ..., "runId": ..., "timestamp": ...},
      "request": {"query": ...},
      "response": {"candidates": [...], "ranking": [...]}
    }
    """
    meta_raw = raw.get("meta", {})
    meta = FieldRunMetadata(
        run_id=meta_raw.get("runId") or meta_raw.get("testId", "unknown"),
        timestamp=meta_raw.get("timestamp", ""),
        dataset=meta_raw.get("dataset"),
    )

    request = raw.get("request", {})
    query = request.get("query", "")

    response = raw.get("response", {})

    retrieved = [
        FieldCandidate(
            id=str(c.get("id", "")),
            name=c.get("name"),
            score=c.get("score"),
        )
        for c in response.get("candidates", [])
    ]

    ranking = [
        FieldRankingEntry(
            rank=i + 1,
            candidate=FieldCandidate(
                id=str(r.get("id", "")),
                name=r.get("name"),
                score=r.get("score"),
            ),
            justification=r.get("justification"),
        )
        for i, r in enumerate(response.get("ranking", []))
    ]

    return FieldTrace(
        meta=meta,
        query=query,
        retrieved_candidates=retrieved,
        ranking=ranking,
        raw=raw,
    )
