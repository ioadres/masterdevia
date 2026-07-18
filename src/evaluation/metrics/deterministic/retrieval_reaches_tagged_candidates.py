"""Does the retrieval pool contain candidates explicitly tagged with the expected skills?

DIAGNOSTIC SIGNAL — NOT A QUALITY GATE.

What this measures: for each expected skill listed in the golden, checks whether
the full retrieval pool (search.precise ∪ search.semantic) contains at least one
candidate with that skill explicitly present in their structured ``skills`` array.

What this does NOT measure:
- Whether candidates with the skill only in their CV text are present (by design —
  substring matching in free text generates false positives).
- Whether the overall ranking quality is good (use LLM-as-judge for that).
- Semantic skill equivalence (e.g. "K8s" ≠ "Kubernetes" — no synonyms, exact match).

Known bias: underestimates quality when the ``skills`` field is sparsely populated
in the candidate dataset. Use as a canary metric: sudden drops indicate retrieval
regression, but absolute pass rate is not a quality score.

Matching rule: exact case-insensitive match.
    ``skill.lower() in [s.lower() for s in candidate.skills]``

Thresholds are initial defaults subject to calibration against real run data.
"""

from __future__ import annotations

from typing import Any

from ._base import TraceMetric, _is_evaluable


class RetrievalReachesTaggedCandidates(TraceMetric):
    """Check that the retrieval pool contains tagged candidates for each expected skill."""

    def __init__(self, threshold: float = 1.0):
        super().__init__(threshold)

    @property
    def __name__(self) -> str:
        return "Retrieval Reaches Tagged Candidates"

    def _evaluate(self, trace: dict[str, Any]) -> tuple[float | None, str]:
        if not _is_evaluable(trace):
            return None, "Trace not evaluable — no retrieval output to inspect."

        expected_skills: list[str] = (trace.get("meta") or {}).get("expected_skills") or []
        if not expected_skills:
            return None, "No expected skills defined in golden — metric not applicable."

        # Build deduplicated pool from both search branches.
        # search.precise and search.semantic can be either:
        #   - a list of candidates (simple shape), or
        #   - a dict with a "candidates" key (pipeline shape: {candidates: [...], ...})
        def _candidates(branch) -> list:
            if isinstance(branch, dict):
                return branch.get("candidates") or []
            return branch or []

        precise = _candidates((trace.get("search") or {}).get("precise"))
        semantic = _candidates((trace.get("search") or {}).get("semantic"))
        seen_ids: set = set()
        pool: list[dict] = []
        for candidate in precise + semantic:
            cid = candidate.get("id")
            if cid not in seen_ids:
                seen_ids.add(cid)
                pool.append(candidate)

        # Per-skill check: is ≥1 pool candidate tagged with this skill?
        per_skill: dict[str, bool] = {}
        for skill in expected_skills:
            skill_lower = skill.lower()
            per_skill[skill] = any(
                skill_lower in [s.lower() for s in (c.get("skills") or [])]
                for c in pool
            )

        covered = sum(per_skill.values())
        total = len(per_skill)
        coverage = covered / total if total else 0.0
        passed = covered == total

        skill_summary = ", ".join(
            f"{s}={'✓' if v else '✗'}" for s, v in per_skill.items()
        )
        reason = f"{covered}/{total} skills have tagged candidates in pool. [{skill_summary}]"

        # Store per_skill for report drill-down.
        self.per_skill = per_skill
        return coverage, reason
