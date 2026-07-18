"""Does the search result pool contain at least one candidate for every expected skill?

Measures what fraction of the *expected* skills from the golden are covered
by at least one candidate in the full search pool (precise ∪ semantic,
deduplicated by id).

    score = covered_expected_skills / total_expected_skills

A score of 1.0 means every expected skill appears in at least one pool
candidate; 0.0 means no expected skill is present anywhere in the pool.

Skill matching uses TWO surfaces (F5):
  1. ``candidate["skills"]``        — exact list match, case-insensitive.
  2. ``candidate["short_description"]`` — case-insensitive substring match.

Edge cases:
  - ``expected_skills`` is empty   → 1.0, "No expected skills defined."
  - Pool is empty AND expectations → 0.0, "No candidates retrieved."

Default threshold: 0.5.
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


class SearchResultsCoverExpectedSkills(TraceMetric):
    def __init__(self, threshold: float = 0.5):
        super().__init__(threshold)

    @property
    def __name__(self) -> str:
        return "Recall@K"

    def _evaluate(self, trace: dict[str, Any]) -> tuple[float, str]:
        expected = [s.lower() for s in trace.get("meta", {}).get("expected_skills", [])]

        if not expected:
            return 1.0, "No expected skills defined."

        # Build deduplicated pool from both search branches.
        search = trace.get("search", {})
        seen_ids: set = set()
        pool: list[dict] = []
        for c in (
            search.get("precise", {}).get("candidates", [])
            + search.get("semantic", {}).get("candidates", [])
        ):
            cid = c.get("id")
            if cid not in seen_ids:
                seen_ids.add(cid)
                pool.append(c)

        if not pool:
            return 0.0, "No candidates retrieved."

        skills_found: list[str] = []
        skills_missing: list[str] = []
        for skill in expected:
            if any(_candidate_has_skill(c, skill) for c in pool):
                skills_found.append(skill)
            else:
                skills_missing.append(skill)

        score = len(skills_found) / len(expected)
        reason = (
            f"{len(skills_found)}/{len(expected)} expected skills covered. "
            f"Found: {sorted(skills_found)}. Missing: {sorted(skills_missing)}."
        )
        return score, reason
