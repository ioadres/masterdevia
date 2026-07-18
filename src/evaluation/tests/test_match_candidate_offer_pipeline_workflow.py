"""Unit tests — root_agent workflow topology and bounded-pool invariant.

Phase 3: proves that:
  1. root_agent edges are unchanged: save_request → create_queries_agent
     → search_parallel_node → rerank_node.
  2. bonus_query is forwarded as a state key but never triggers a standalone
     retrieval branch — the pool is bounded by precise + semantic only.

Import strategy: same pre-mocking pattern as other pipeline test modules.
"""
import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

# ── Pre-mock heavy dependencies ────────────────────────────────────────────
for _m in (
    "google",
    "google.adk",
    "google.adk.workflow",
    "google.adk.agents.readonly_context",
    "google.adk.models",
    "google.adk.models.lite_llm",
    "retrieval.settings",
    "retrieval.hybrid",
    "retrieval.pipeline",
):
    sys.modules.setdefault(_m, MagicMock())

# ── Real imports ───────────────────────────────────────────────────────────
import pytest
from retrieval.candidate import CandidateResult

from match_candidate_offer_pipeline.schemas import CandidateList, HypotheticalCV, SearchQueries
from match_candidate_offer_pipeline.nodes.search import search_parallel_node
from match_candidate_offer_pipeline.nodes.rerank import _merge_candidates, rerank_node
from match_candidate_offer_pipeline.nodes.bonus_adjust import bonus_adjust_node


def _run(coro):
    return asyncio.run(coro)


# ══════════════════════════════════════════════════════════════════════════
# Phase 3.1 — root_agent workflow node sequence
# ══════════════════════════════════════════════════════════════════════════


class TestRootAgentEdges:
    """root_agent edges must follow the 3-agent fan-out topology:

    save_request -> {precise_agent, semantic_agent} -> join_queries -> bonus_agent
    -> assemble_queries_node -> search_parallel_node -> rerank_node -> bonus_adjust_node.
    """

    def test_root_agent_module_imports_correct_nodes(self):
        """Verify root_agent exposes the fan-out nodes in its namespace."""
        import importlib

        ra = importlib.import_module("match_candidate_offer_pipeline.root_agent")

        for attr in (
            "precise_agent",
            "semantic_agent",
            "bonus_agent",
            "join_queries",
            "assemble_queries_node",
            "search_parallel_node",
            "rerank_node",
            "bonus_adjust_node",
            "root_agent",
        ):
            assert hasattr(ra, attr), (
                f"{attr} must be importable from root_agent namespace"
            )

    def test_root_agent_workflow_constructed_with_fanout_join_topology(self):
        """Workflow must be built with the fan-out + JoinNode + assemble chain.

        The single create_queries_agent was split into precise_agent ∥ semantic_agent
        (fan-out), gated by join_queries (JoinNode), followed by bonus_agent and the
        deterministic assemble_queries_node before search.
        """
        import importlib

        ra = importlib.import_module("match_candidate_offer_pipeline.root_agent")

        adk_mock = sys.modules["google.adk"]
        workflow_cls = adk_mock.Workflow

        assert workflow_cls.called, (
            "root_agent must call Workflow() to construct the pipeline"
        )
        call = workflow_cls.call_args
        edges = (call.kwargs or {}).get("edges") or (
            call.args[0] if call.args else None
        )
        assert edges is not None, "Workflow call must include an 'edges' argument"
        assert len(edges) == 1, "pipeline is a single chain edge item"

        chain = edges[0]
        assert chain == (
            "START",
            ra.save_request,
            (ra.precise_agent, ra.semantic_agent),
            ra.join_queries,
            ra.bonus_agent,
            ra.assemble_queries_node,
            search_parallel_node,
            rerank_node,
            bonus_adjust_node,
        )

    def test_fanout_element_is_tuple_of_precise_and_semantic(self):
        """The parallel branch must be expressed as a tuple element (ADK fan-out)."""
        import importlib

        ra = importlib.import_module("match_candidate_offer_pipeline.root_agent")
        call = sys.modules["google.adk"].Workflow.call_args
        edges = (call.kwargs or {}).get("edges") or call.args[0]
        fanout = edges[0][2]
        assert isinstance(fanout, tuple) and len(fanout) == 2, (
            "precise+semantic must be a 2-tuple element to trigger ADK fan-out"
        )
        assert fanout == (ra.precise_agent, ra.semantic_agent)


# ══════════════════════════════════════════════════════════════════════════
# Phase 3.2 — Bounded pool invariant
# ══════════════════════════════════════════════════════════════════════════


class TestBoundedPoolInvariant:
    """The candidate pool passed to rerank is bounded by precise + semantic only."""

    def _build_candidate_list(self, source: str, ids: list[int]) -> CandidateList:
        from match_candidate_offer_pipeline.schemas import Candidate

        return CandidateList(
            candidates=[
                Candidate(id=i, score=0.9 - i * 0.01, skills=["Python"], location="", cv="cv")
                for i in ids
            ],
            query_source=source,
            query_used=f"{source} query",
            total_found=len(ids),
        )

    def test_only_precise_and_semantic_candidates_reach_rerank(self):
        """Spec: candidates from bonus_query never enter the rerank pool.

        The node_input to rerank_node contains exactly 2 CandidateLists
        (precise + semantic). bonus_query is only a scalar string — it never
        produces a CandidateList, so the pool is strictly {precise ∪ semantic}.
        """
        precise_ids = [1, 2, 3]
        semantic_ids = [2, 3, 4]  # partial overlap — deduped by RRF
        expected_pool_ids = set(precise_ids) | set(semantic_ids)  # {1,2,3,4}

        node_input = [
            self._build_candidate_list("precise", precise_ids),
            self._build_candidate_list("semantic", semantic_ids),
        ]

        candidates_at_rerank: list = []

        def _capture_rerank(offer_job, candidates, top_k=10):
            candidates_at_rerank.extend(candidates)
            return candidates

        mock_pipeline = MagicMock()
        mock_pipeline.rerank.side_effect = _capture_rerank

        with patch(
            "match_candidate_offer_pipeline.nodes.rerank.RetrievalPipeline",
            return_value=mock_pipeline,
        ):
            with patch("match_candidate_offer_pipeline.nodes.rerank.Event"):
                _run(
                    rerank_node(
                        node_input,
                        precise_query="python backend",
                    )
                )

        ids_at_rerank = {c.id for c in candidates_at_rerank}

        # All IDs at rerank must come from precise+semantic — no extras from bonus
        assert ids_at_rerank <= expected_pool_ids, (
            f"Unexpected candidate IDs at rerank: {ids_at_rerank - expected_pool_ids}. "
            "bonus_query must NEVER introduce new candidates."
        )
        # Conversely, the expected IDs are all present (dedup was correct)
        assert ids_at_rerank == expected_pool_ids

    def test_bonus_adjust_node_never_admits_new_candidates(self):
        """Final bonus step must only reorder/rerescore the reranked candidate set."""
        from match_candidate_offer_pipeline.schemas import Candidate

        reranked = [
            Candidate(id=1, score=0.87, skills=["Python"], location="", cv="cv"),
            Candidate(id=2, score=0.86, skills=["Kubernetes"], location="", cv="cv"),
        ]
        captured_output: list = []

        def _event(output=None, state=None):
            if output is not None:
                captured_output.extend(output)
            return MagicMock()

        from match_candidate_offer_pipeline.nodes.bonus_adjust import bonus_adjust_node

        with patch("match_candidate_offer_pipeline.nodes.bonus_adjust.Event", side_effect=_event):
            _run(bonus_adjust_node(reranked, bonus_query="Kubernetes Helm"))

        assert {candidate.id for candidate in captured_output} == {1, 2}

    def test_search_parallel_node_returns_exactly_two_result_lists(self):
        """search_parallel_node output is always len=2 — precise + semantic."""
        captured_output: list = []

        def _capturing_event(output=None, state=None):
            if output is not None:
                captured_output.extend(output)
            return MagicMock()

        with patch(
            "match_candidate_offer_pipeline.nodes.search.Event",
            side_effect=_capturing_event,
        ):
            with patch(
                "match_candidate_offer_pipeline.nodes.search._search_parallel",
                new_callable=AsyncMock,
                return_value=[
                    self._build_candidate_list("precise", [1, 2]),
                    self._build_candidate_list("semantic", [3, 4]),
                ],
            ):
                _run(
                    search_parallel_node(
                        SearchQueries(
                            precise_query="python",
                            semantic_query=HypotheticalCV(profile="backend engineer"),
                            bonus_query="AWS Docker",
                        ),
                        [1, 2, 3, 4],
                    )
                )

        # Exactly 2 CandidateLists in the Event output
        assert len(captured_output) == 2
        sources = {cl.query_source for cl in captured_output}
        assert sources == {"precise", "semantic"}, (
            f"Expected only precise+semantic in output, got: {sources}"
        )


# ══════════════════════════════════════════════════════════════════════════
# Phase 3.3 — SearchQueries fixture compatibility
# ══════════════════════════════════════════════════════════════════════════


class TestSearchQueriesThreeFieldPayload:
    """Three-field SearchQueries payloads must pass through the pipeline unchanged."""

    def test_three_field_json_round_trip(self):
        """A three-field JSON payload must deserialise and re-serialise cleanly.

        semantic_query is a structured HyDE object (HypotheticalCV); precise/bonus stay strings.
        """
        import json

        payload = {
            "precise_query": "Python Django REST API senior engineer",
            "semantic_query": {
                "profile": "Backend engineer who designs data models and owns API contracts",
                "location": "",
                "skills": ["Python", "Django", "REST"],
                "experience": ["Designed data models", "Owned API contracts"],
                "studies": [],
            },
            "bonus_query": "AWS Lambda Docker CI/CD GitOps certifications",
        }
        q = SearchQueries.model_validate(payload)
        dumped = json.loads(q.model_dump_json())
        assert dumped["precise_query"] == payload["precise_query"]
        assert dumped["semantic_query"] == payload["semantic_query"]
        assert dumped["bonus_query"] == payload["bonus_query"]

    def test_bonus_query_value_preserved_in_state_after_search(self):
        """After search_parallel_node, state['bonus_query'] equals the input."""
        queries = SearchQueries(
            precise_query="Go microservices gRPC",
            semantic_query=HypotheticalCV(profile="Backend engineer with microservices experience"),
            bonus_query="Kubernetes Istio service mesh",
        )
        captured: dict = {}

        def _event(**kwargs):
            captured.update(kwargs.get("state") or {})
            return MagicMock()

        with patch("match_candidate_offer_pipeline.nodes.search.Event", side_effect=_event):
            with patch(
                "match_candidate_offer_pipeline.nodes.search._search_parallel",
                new_callable=AsyncMock,
                return_value=[
                    CandidateList(
                        candidates=[], query_source="precise", query_used="q", total_found=0
                    ),
                    CandidateList(
                        candidates=[], query_source="semantic", query_used="q", total_found=0
                    ),
                ],
            ):
                _run(search_parallel_node(queries, [1]))

        assert captured.get("bonus_query") == "Kubernetes Istio service mesh"
