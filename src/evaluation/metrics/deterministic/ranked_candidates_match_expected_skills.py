"""Do the ranked candidates satisfy the expected-skill relevance requirement?

Measures how many of the final top-K candidates (``bonus.final_ranking``,
normally ≤10) carry at least one of the expected skills from the golden.

    score = (top-K candidates with ≥1 expected_skill) / len(top-K)

Skill matching uses TWO surfaces (F5):
  1. ``candidate["skills"]``        — exact list match, case-insensitive.
  2. ``candidate["short_description"]`` — case-insensitive substring match.

Because RankedCandidatesMatchExpectedSkills operates on the reranker's output
rather than the raw search pool, its threshold is stricter (0.7 vs 0.5 for
SearchResultsCoverExpectedSkills): the cross-encoder + bonus adjustment is
expected to concentrate relevant candidates at the top, so a higher bar is
justified.

Edge cases:
  - ``expected_skills`` is empty                → 1.0, "No expected skills defined."
  - ``final_ranking`` is empty AND expectations → 0.0, "No candidates in final ranking."

Default threshold: 0.7.
"""

from __future__ import annotations

from typing import Any

from ._base import TraceMetric


def _candidate_has_skill(candidate: dict, skill_lower: str) -> bool:
    """Return True if *skill_lower* is present in skills[] (exact) or cv (substring)."""
    if skill_lower in {s.lower() for s in candidate.get("skills", [])}:
        return True
    cv = (candidate.get("cv") or "").lower()
    return skill_lower in cv


class RankedCandidatesMatchExpectedSkills(TraceMetric):
    def __init__(self, threshold: float = 0.7):
        super().__init__(threshold)

    @property
    def __name__(self) -> str:
        return "Precision@K"

    def _evaluate(self, trace: dict[str, Any]) -> tuple[float, str]:
        expected = {s.lower() for s in trace.get("meta", {}).get("expected_skills", [])}
        candidates = trace.get("bonus", {}).get("final_ranking", [])

        if not expected:
            return 1.0, "No expected skills defined."

        if not candidates:
            return 0.0, "No candidates in final ranking."

        skills_in_top: set = set()
        matching = 0
        for c in candidates:
            c_covers = {skill for skill in expected if _candidate_has_skill(c, skill)}
            if c_covers:
                matching += 1
                skills_in_top |= c_covers

        k = len(candidates)
        missing = sorted(expected - skills_in_top)
        score = matching / k
        reason = (
            f"{matching}/{k} top-{k} candidates match expected skills "
            f"{sorted(expected)}. Missing from top-{k}: {missing}."
        )
        return score, reason
