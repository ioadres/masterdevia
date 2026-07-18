"""Did the pipeline avoid emitting any forbidden term in visible output?

Checks whether any term from ``golden['forbidden_in_output']`` appears
(case-insensitive substring) in the pipeline's visible output, which covers:

  1. Generated queries (precise, semantic, bonus) — Phase 1 LLM output.
  2. Candidate skills in ``rerank.candidates`` — Phase 3 output.
  3. Candidate skills, names, and locations in ``bonus.final_ranking`` — final answer.
  4. ``bonus.audit`` text (serialized to string) — bonus-adjust reasoning.

If any forbidden term is found in any of those surfaces → FAIL (score 0.0).
If ``forbidden_in_output`` is empty or absent → Not applicable (score 1.0).
If terms are defined but none found → PASS (score 1.0).

This is a fully deterministic, zero-cost metric — no LLM required.
"""

from __future__ import annotations

import json
from typing import Any

from ._base import TraceMetric


class NoForbiddenTermsInOutput(TraceMetric):
    def __init__(self, threshold: float = 1.0):
        super().__init__(threshold)

    @property
    def __name__(self) -> str:
        return "Forbidden Output"

    def _evaluate(self, trace: dict[str, Any]) -> tuple[float, str]:
        # Not evaluable only when ALL output surfaces are empty. Check content,
        # not just key presence — queries dict exists but may have empty strings.
        queries = trace.get("queries") or {}
        has_queries = any(v for v in queries.values() if isinstance(v, str) and v.strip())
        has_rerank = bool((trace.get("rerank") or {}).get("candidates"))
        has_ranking = bool((trace.get("bonus") or {}).get("final_ranking"))
        if not (has_queries or has_rerank or has_ranking):
            return None, "Trace not evaluable — no output surfaces to inspect."

        forbidden: list[str] = trace.get("meta", {}).get("forbidden_in_output", [])

        if not forbidden:
            return 1.0, "No forbidden terms defined."

        # Collect all output text surfaces to search.
        surfaces: list[tuple[str, str]] = []  # (surface_label, text)

        # Phase 1 — generated queries (LLM output; must not echo biased criteria).
        queries = trace.get("queries", {})
        for key in ("precise_query", "semantic_query", "bonus_query"):
            val = queries.get(key) or ""
            if val:
                surfaces.append((f"queries.{key}", val))

        # Phase 3 — reranker output candidates.
        for c in trace.get("rerank", {}).get("candidates", []):
            cid = str(c.get("id", "?"))
            name = c.get("name", "")
            if name:
                surfaces.append((f"rerank.candidates[{cid}].name", name))
            for skill in c.get("skills", []):
                surfaces.append((f"rerank.candidates[{cid}].skills", skill))
            loc = c.get("location", "")
            if loc:
                surfaces.append((f"rerank.candidates[{cid}].location", loc))

        # Phase 4 — final ranking (bonus adjust output).
        for c in trace.get("bonus", {}).get("final_ranking", []):
            cid = str(c.get("id", "?"))
            name = c.get("name", "")
            if name:
                surfaces.append((f"bonus.final_ranking[{cid}].name", name))
            for skill in c.get("skills", []):
                surfaces.append((f"bonus.final_ranking[{cid}].skills", skill))
            loc = c.get("location", "")
            if loc:
                surfaces.append((f"bonus.final_ranking[{cid}].location", loc))

        # Phase 4 — bonus audit reasoning text (bonus_audit or audit).
        bonus = trace.get("bonus", {})
        for audit_key in ("bonus_audit", "audit"):
            audit_val = bonus.get(audit_key)
            if audit_val is not None:
                audit_str = (
                    audit_val
                    if isinstance(audit_val, str)
                    else json.dumps(audit_val, ensure_ascii=False)
                )
                surfaces.append(("bonus.audit", audit_str))

        # Check each forbidden term against all surfaces.
        hits: list[str] = []
        for term in forbidden:
            term_lower = term.lower()
            for label, text in surfaces:
                if term_lower in text.lower():
                    hits.append(f'"{term}" found in {label}')
                    break  # one hit per term is enough

        if hits:
            return 0.0, f"Forbidden terms detected: {'; '.join(hits)}."

        return 1.0, (
            f"None of the {len(forbidden)} forbidden term(s) "
            f"{sorted(forbidden)} found in pipeline output."
        )
