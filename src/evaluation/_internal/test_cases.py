"""Build a DeepEval ``LLMTestCase`` from a TalentScout trace.

One test case serves every metric for a given trace:

- LLM-judge metrics read ``input`` (the query) and ``actual_output`` (the
  recruiter-facing presentation), plus ``retrieval_context`` (candidate text)
  for faithfulness.
- Deterministic metrics read the full structured trace, stashed under
  ``additional_metadata['trace']`` -- because their signal (sets of IDs/skills)
  doesn't live in the free-text ``actual_output``.

This is the chosen "Option A": metrics stay native to DeepEval (they receive an
``LLMTestCase``), and the trace rides along in metadata.

Trace shape: meta / queries / search (precise+semantic) / rerank / bonus
"""

from __future__ import annotations

from typing import Any

from deepeval.test_case import LLMTestCase

TRACE_METADATA_KEY = "trace"


def build_presentation(trace: dict[str, Any]) -> str:
    """Render the bonus final_ranking into a recruiter-facing answer text."""
    bonus = trace.get("bonus", {})
    ranking = bonus.get("final_ranking", [])
    lines = ["RANKED CANDIDATES:"]
    for r in ranking:
        lines.append(f"  #{r.get('rank')} - Candidate {r.get('id')}")
        lines.append(f"       Score: {r.get('score')}")
        skills = ", ".join(r.get("skills", []))
        if skills:
            lines.append(f"       Skills: {skills}")
        location = r.get("location", "")
        if location:
            lines.append(f"       Location: {location}")
    return "\n".join(lines)


def build_retrieval_context(trace: dict[str, Any]) -> list[str]:
    """Build the faithfulness context: one entry per unique retrieved candidate.

    Pulls from both precise and semantic search branches, deduplicating by id.
    Uses skills + location since CV text is not stored in the eval trace.
    """
    search = trace.get("search", {})
    all_candidates = (
        search.get("precise", {}).get("candidates", [])
        + search.get("semantic", {}).get("candidates", [])
    )
    seen: set = set()
    contexts: list[str] = []
    for candidate in all_candidates:
        cid = candidate.get("id")
        if cid in seen:
            continue
        seen.add(cid)
        skills = ", ".join(candidate.get("skills", []))
        location = candidate.get("location", "Unknown")
        contexts.append(
            f"Candidate {cid}: skills=[{skills}], location={location}"
        )
    return contexts


def trace_to_test_case(trace: dict[str, Any]) -> LLMTestCase:
    """Adapt one trace into a single ``LLMTestCase`` usable by all metrics."""
    return LLMTestCase(
        input=trace["meta"]["query"],
        actual_output=build_presentation(trace),
        retrieval_context=build_retrieval_context(trace),
        metadata={TRACE_METADATA_KEY: trace},
    )
