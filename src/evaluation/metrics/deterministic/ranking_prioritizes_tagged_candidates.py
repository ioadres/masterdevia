"""Does the top-3 of the final ranking contain candidates tagged with the expected skills?

DIAGNOSTIC SIGNAL — NOT A QUALITY GATE.

What this measures: for each expected skill listed in the golden, checks whether
the top-3 entries of ``bonus.final_ranking`` contain at least one candidate with
that skill explicitly present in their structured ``skills`` array.

What this does NOT measure:
- Whether the overall ranking order is correct (use LLM-as-judge for that).
- Whether candidates with the skill only in their CV text appear (by design).
- Semantic skill equivalence (no synonyms, exact match only).

Known bias: underestimates quality when the ``skills`` field is sparsely populated.
If this metric fails but RetrievalReachesTaggedCandidates passes, the reranker is
discarding structurally-tagged candidates — worth investigating.

Matching rule: exact case-insensitive match on the ``skills`` array.
Thresholds are initial defaults subject to calibration against real run data.
"""

from __future__ import annotations

from typing import Any

from ._base import TraceMetric, _is_evaluable

_TOP_K = 3


class RankingPrioritizesTaggedCandidates(TraceMetric):
    """Check that the top-K final ranking has tagged candidates for each expected skill."""

    def __init__(self, threshold: float = 1.0):
        super().__init__(threshold)

    @property
    def __name__(self) -> str:
        return "Ranking Prioritizes Tagged Candidates"

    def _evaluate(self, trace: dict[str, Any]) -> tuple[float | None, str]:
        if not _is_evaluable(trace):
            return None, "Trace not evaluable — no ranking output to inspect."

        expected_skills: list[str] = (trace.get("meta") or {}).get("expected_skills") or []
        if not expected_skills:
            return None, "No expected skills defined in golden — metric not applicable."

        top_k = ((trace.get("bonus") or {}).get("final_ranking") or [])[:_TOP_K]

        per_skill: dict[str, bool] = {}
        for skill in expected_skills:
            skill_lower = skill.lower()
            per_skill[skill] = any(
                skill_lower in [s.lower() for s in (c.get("skills") or [])]
                for c in top_k
            )

        covered = sum(per_skill.values())
        total = len(per_skill)
        coverage = covered / total if total else 0.0

        skill_summary = ", ".join(
            f"{s}={'✓' if v else '✗'}" for s, v in per_skill.items()
        )
        reason = (
            f"{covered}/{total} skills have tagged candidates in top-{_TOP_K}. "
            f"[{skill_summary}]"
        )

        self.per_skill = per_skill
        return coverage, reason
