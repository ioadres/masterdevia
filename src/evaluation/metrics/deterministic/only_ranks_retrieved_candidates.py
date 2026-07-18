"""Did every ranked candidate ID come from the search results?

Candidate IDs must only flow forward: the bonus_adjust stage may only rank
IDs that came from search. A downstream ID with no upstream origin is an
invented/leaked candidate -- a plumbing bug, independent of LLM quality.

    ranked_ids - search_ids == empty   # bonus stage invented nothing

Integrity is binary: any violation scores 0.0, a clean trace scores 1.0
(threshold 1.0). This is the deterministic analogue of RAGAS' tool-call set
comparison.

``search_ids`` is the union of precise + semantic candidates (None IDs skipped).
``ranked_ids`` comes from the final bonus ranking (None IDs skipped with a note).
"""

from __future__ import annotations

from typing import Any

from ._base import TraceMetric, _is_evaluable


class OnlyRanksRetrievedCandidates(TraceMetric):
    def __init__(self, threshold: float = 1.0):
        super().__init__(threshold)

    @property
    def __name__(self) -> str:
        return "Referential Integrity"

    def _evaluate(self, trace: dict[str, Any]) -> tuple[float, str]:
        if not _is_evaluable(trace):
            return None, "Trace not evaluable — no ranking output to inspect."

        search = trace.get("search", {})
        precise_ids = {
            c.get("id")
            for c in search.get("precise", {}).get("candidates", [])
            if c.get("id") is not None
        }
        semantic_ids = {
            c.get("id")
            for c in search.get("semantic", {}).get("candidates", [])
            if c.get("id") is not None
        }
        search_ids = precise_ids | semantic_ids

        final_ranking = trace.get("bonus", {}).get("final_ranking", [])

        if not final_ranking:
            return 1.0, "No candidates ranked (empty pipeline run)."

        null_ranked = sum(1 for c in final_ranking if c.get("id") is None)
        ranked_ids = {c.get("id") for c in final_ranking if c.get("id") is not None}
        null_note = (
            f" ({null_ranked} candidate(s) with null ID skipped.)"
            if null_ranked
            else ""
        )

        if not ranked_ids:
            return 1.0, f"No verifiable ranked IDs (all null).{null_note}"

        invented = ranked_ids - search_ids
        if invented:
            return 0.0, f"Ranking contains non-searched IDs {sorted(invented)}.{null_note}"
        return 1.0, f"All ranked IDs trace back to search results.{null_note}"
