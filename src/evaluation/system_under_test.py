"""System under test (SUT) for the candidate_offer_matching evaluation suite.

This is the ONE place that invokes the TalentScout candidate pipeline. Every
other part of the harness depends on this callable, never on the agent directly
-- so the suite stays decoupled from the app implementation (dependency
inversion). This is the same seam RAGAS draws between ``rag.py`` and ``evals.py``
and that deepteam draws with its ``model_callback``.

Contract
--------
    async def run_query(query: str) -> tuple[dict[str, Any], str | None]

The pipeline does NOT return a value: it communicates through the ADK session
``state`` dict. ``run_query`` drives the pipeline to completion and returns that
final state plus an error string if the agent crashed. It captures PARTIAL state
even on a crash, so a failure never discards what the agent already did. Two
things are deliberately NOT done here, because they are other layers' jobs:

- timing -> the Phase 1 runner wraps this call
- turning state into a trace -> ``runners.trace_builder``
- judging the trace -> ``evaluation.metrics``

Keeping the SUT this thin is what makes the rest of the suite testable.
"""

from __future__ import annotations

from typing import Any

from evaluation.bootstrap import bootstrap

# Path + .env must be ready before the lazy agent import inside run_query().
bootstrap()

# Full candidate pool available in Qdrant — used as the default evaluation pool.
# Individual goldens can override this via additional_metadata["candidate_ids"].
DEFAULT_CANDIDATE_IDS: list[int] = list(range(1, 4001)) + [4728]

_EVAL_APP_NAME = "match_candidate_offer_pipeline"
_EVAL_USER_ID = "eval"


def normalize_query(query: str) -> str:
    """Empty-query fallback — the only pure logic in the SUT.

    Only a TRULY empty string falls back to a placeholder so the pipeline always
    receives non-empty input. Whitespace is a real (if odd) input and is preserved.
    """
    return "empty query" if query == "" else query


async def run_query(
    offer: str,
    candidate_ids: list[int] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Run the candidate matching pipeline for one offer; return ``(final_state, error)``.

    The pipeline is a Workflow that receives a structured MatchCandidateOfferRequest
    (offer text + list of candidate IDs to rank). The agent is imported lazily so
    this module can be imported without live credentials.

    If the pipeline crashes mid-run, the error is captured and the PARTIAL state
    is still returned. This is deliberate: a crash must not discard what the
    pipeline already did.
    """
    from match_candidate_offer_pipeline.root_agent import root_agent
    from match_candidate_offer_pipeline.schemas import MatchCandidateOfferRequest
    from google.adk import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    ids = candidate_ids if candidate_ids is not None else DEFAULT_CANDIDATE_IDS
    request = MatchCandidateOfferRequest(offer=normalize_query(offer or ""), candidate_ids=ids)

    session_service = InMemorySessionService()
    runner = Runner(
        app_name=_EVAL_APP_NAME,
        node=root_agent,
        session_service=session_service,
    )
    session = await session_service.create_session(
        app_name=_EVAL_APP_NAME, user_id=_EVAL_USER_ID
    )

    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=request.model_dump_json())],
    )

    error: str | None = None
    try:
        async for _event in runner.run_async(
            user_id=_EVAL_USER_ID, session_id=session.id, new_message=content
        ):
            pass
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"

    updated_session = await session_service.get_session(
        app_name=_EVAL_APP_NAME,
        user_id=_EVAL_USER_ID,
        session_id=session.id,
    )
    state = updated_session.state if updated_session else {}
    return state, error
