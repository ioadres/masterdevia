# ── ENV BOOTSTRAP (before any import that reads credentials) ──────────────────
# src/.env is the single source of truth for all keys (GEMINI_API_KEY, COHERE,
# QDRANT...). Entrypoints that load it explicitly (presentation backend,
# evaluation bootstrap) work fine. `adk web`, however, only loads the per-agent
# .env — which is just a pointer comment ("Keys moved to src/.env") — so LiteLLM
# never sees GEMINI_API_KEY and Gemini auth fails. Loading src/.env here makes the
# agent self-sufficient regardless of entrypoint. override=True so stale shell
# vars do not shadow the project credentials.
from pathlib import Path as _Path

from dotenv import load_dotenv as _load_dotenv

_load_dotenv(_Path(__file__).resolve().parents[2] / ".env", override=True)

from google.adk import Event, Workflow
from google.adk.workflow import JoinNode

from .create_queries_agent.agent import (
    bonus_agent,
    precise_agent,
    semantic_agent,
)
from .schemas import MatchCandidateOfferRequest
from .nodes import (
    assemble_queries_node,
    bonus_adjust_node,
    rerank_node,
    search_parallel_node,
)


def save_request(node_input: MatchCandidateOfferRequest) -> Event:
    """Persists offer and candidate IDs to state and forwards offer downstream."""
    return Event(
        output=node_input.offer,
        state={"offer": node_input.offer, "candidateIds": node_input.candidate_ids},
    )


# Fan-in gate: wait for ALL three query agents (precise, semantic, bonus) before
# assembling. bonus_agent now runs in the parallel fan-out instead of waiting for
# the other two — this collapses two sequential LLM stages into one (~40% faster).
# Tradeoff: bonus no longer reads precise/semantic from state to de-duplicate; its
# instruction falls back to "(none)" and generates purely from the offer. Since the
# bonus query is only a bounded post-rerank tie-break boost, the quality impact is
# minimal.
join_queries = JoinNode(name="join_queries")


root_agent = Workflow(
    name="match_candidate_offer_pipeline",
    description="Finds top 10 candidates from applicant pool based on offer matching.",
    edges=[
        (
            "START",
            save_request,
            # Fan-out: all three query agents generated in parallel.
            (precise_agent, semantic_agent, bonus_agent),
            # Fan-in gate: wait for all three before assembling.
            join_queries,
            # Deterministic merge of the 3 agent outputs -> SearchQueries.
            assemble_queries_node,
            search_parallel_node,
            rerank_node,
            bonus_adjust_node,
        ),
    ],
)
