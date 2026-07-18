"""Turn a raw ADK session ``state`` into a structured, serializable trace.

A trace is *pure data*: a faithful record of what the agent did for one golden.
It deliberately carries NO judgement (no scores, no pass/fail) -- evaluating the
trace is Phase 2's job, done by ``evaluation.metrics``.
Keeping "what happened" separate from "how good it was" lets us re-judge cached
traces without re-running the expensive agent.

The builder is pure Python over plain dicts: no agent import, no LLM, no I/O.
That makes every extractor trivially unit-testable with synthetic state.

Trace shape mirrors the real pipeline:
    START → save_request → {precise_agent ∥ semantic_agent} → join_queries
          → bonus_agent → assemble_queries_node → search_parallel_node
          → rerank_node → bonus_adjust_node

Keys produced per phase:
    queries: precise_query, semantic_query, bonus_query
    search:  precise { candidates, query_used, total_found }
             semantic { candidates, query_used, total_found }
             total_retrieved
    rerank:  candidates [id/score/skills/location], total
    bonus:   final_ranking [id/rank/score/skills/location], total, audit

Note: ``category`` is intentionally excluded from the trace meta.
The candidate_offer_matching package does not slice evals by category.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from deepeval.dataset import Golden


def _slim_candidates(cand_list: list[dict]) -> list[dict]:
    """Keep id/score/skills/location. Strips everything else, incl. cv/raw_text.

    CV text is intentionally NOT stored in the eval trace: retrieval_context is
    built from skills + location (see _internal.test_cases.build_retrieval_context),
    and keeping full CVs would bloat every cached trace.
    """
    return [
        {
            "id": c.get("id"),
            "score": c.get("score"),
            "skills": c.get("skills", []),
            "location": c.get("location", ""),
        }
        for c in cand_list
    ]


def extract_queries(state: dict[str, Any]) -> dict[str, Any]:
    """Read the three generated queries from state."""
    return {
        "precise_query": state.get("precise_query", ""),
        "semantic_query": state.get("semantic_query", ""),
        "bonus_query": state.get("bonus_query", ""),
    }


def extract_search(state: dict[str, Any]) -> dict[str, Any]:
    """Build the search section from search_precise / search_semantic state keys."""
    precise_raw = state.get("search_precise") or {}
    semantic_raw = state.get("search_semantic") or {}

    precise_cands = _slim_candidates(precise_raw.get("candidates", []))
    semantic_cands = _slim_candidates(semantic_raw.get("candidates", []))

    return {
        "precise": {
            "candidates": precise_cands,
            "query_used": precise_raw.get("query_used", ""),
            "total_found": precise_raw.get("total_found", len(precise_cands)),
        },
        "semantic": {
            "candidates": semantic_cands,
            "query_used": semantic_raw.get("query_used", ""),
            "total_found": semantic_raw.get("total_found", len(semantic_cands)),
        },
        "total_retrieved": state.get(
            "search_total_found",
            len(precise_cands) + len(semantic_cands),
        ),
    }


def extract_rerank(state: dict[str, Any]) -> dict[str, Any]:
    """Build the rerank section from reranked_candidates / reranked_total."""
    candidates = state.get("reranked_candidates") or []
    return {
        "candidates": _slim_candidates(candidates),
        "total": state.get("reranked_total", len(candidates)),
    }


def extract_bonus(state: dict[str, Any]) -> dict[str, Any]:
    """Build the bonus section from best_candidates / best_candidates_total / bonus_audit."""
    best = state.get("best_candidates") or []
    final_ranking = [
        {
            "id": c.get("id"),
            "rank": i + 1,
            "score": c.get("score"),
            "skills": c.get("skills", []),
            "location": c.get("location", ""),
        }
        for i, c in enumerate(best)
    ]
    return {
        "final_ranking": final_ranking,
        "total": state.get("best_candidates_total", len(best)),
        "audit": state.get("bonus_audit") or {},
    }


def build_trace(
    golden: Golden,
    state: dict[str, Any],
    *,
    elapsed_seconds: float,
    error: str | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Assemble the full trace for one golden run.

    ``state`` is the SUT output; ``elapsed_seconds`` and ``error`` are supplied
    by the Phase 1 runner (which owns timing and crash capture, not the SUT).
    The golden's domain metadata is copied into ``meta`` -- ``category`` is
    intentionally excluded; this package does not slice by category.
    """
    metadata = golden.additional_metadata or {}
    return {
        "meta": {
            "query_id": metadata.get("id"),
            "query": golden.input,
            "expected_skills": metadata.get("expected_skills", []),
            "notes": metadata.get("notes", ""),
            "max_latency_seconds": metadata.get("max_latency_seconds"),
            "forbidden_in_output": metadata.get("forbidden_in_output", []),
            "timestamp": timestamp or datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed_seconds, 2),
            "error": error,
        },
        "queries": extract_queries(state),
        "search": extract_search(state),
        "rerank": extract_rerank(state),
        "bonus": extract_bonus(state),
    }
