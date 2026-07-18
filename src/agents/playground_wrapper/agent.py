"""Thin wrapper exposing match_candidate_offer_pipeline in ADK Web / Playground.

The outer Agent accepts a JSON message from the user, validates it, extracts
the fields, and calls ``run_match_pipeline`` — a typed function tool that
drives the internal Workflow via ``Runner(node=...)``.

Key properties
--------------
* AgentTool is intentionally NOT used: Workflow is a BaseNode, not a BaseAgent,
  so AgentTool's _get_declaration() would crash on the missing sub_agents attr.
* All ADK logging and state are preserved: the Workflow runs in a child Runner
  inside the same OS process; state delta is propagated back to the parent
  session via tool_context.state.update().
* The function tool exposes typed parameters (offer: str, candidate_ids: list[int])
  so the LLM never needs to pass raw JSON to the tool — it extracts the fields
  from the user's message and calls the tool with proper types.

Usage from ADK Web / Playground chat
-------------------------------------
    {"offer": "Senior Python Developer, FastAPI, 3+ years...", "candidate_ids": [1, 2, 3]}
"""

from google.adk import Agent
from google.adk.tools import ToolContext
from google.genai import types
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService

from match_candidate_offer_pipeline.root_agent import root_agent
from match_candidate_offer_pipeline.schemas import MatchCandidateOfferRequest
from settings import FAST_MODEL


async def run_match_pipeline(
    offer: str,
    candidate_ids: list[int],
    tool_context: ToolContext,
) -> str:
    """Find the best matching candidates for a job offer from the applicant pool.

    Args:
        offer: Full job description text.
        candidate_ids: List of integer applicant IDs to score and rank.

    Returns:
        Human-readable Markdown table of the top-ranked candidates.
    """
    request = MatchCandidateOfferRequest(offer=offer, candidate_ids=candidate_ids)

    session_svc = InMemorySessionService()
    runner = Runner(
        app_name="match_candidate_offer_pipeline",
        node=root_agent,
        session_service=session_svc,
    )

    session = await session_svc.create_session(
        app_name="match_candidate_offer_pipeline",
        user_id="playground",
    )

    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=request.model_dump_json())],
    )

    # Run the workflow; propagate every state delta back to the parent session.
    final_state: dict = {}
    async for event in runner.run_async(
        user_id=session.user_id,
        session_id=session.id,
        new_message=content,
    ):
        if event.actions and event.actions.state_delta:
            final_state.update(event.actions.state_delta)
            tool_context.state.update(event.actions.state_delta)

    await runner.close()

    best_candidates: list[dict] = final_state.get("best_candidates", [])
    total: int = final_state.get("best_candidates_total", len(best_candidates))

    if not best_candidates:
        return (
            "Pipeline complete — no candidates matched.\n"
            "Verify that the provided IDs exist in the search index."
        )

    lines = [f"**Pipeline complete** — {total} candidate(s) ranked.\n"]
    lines.append("| Rank | ID | Score | Location | Top Skills |")
    lines.append("|------|----|-------|----------|------------|")
    for rank, c in enumerate(best_candidates, start=1):
        top_skills = ", ".join(c.get("skills", [])[:3]) or "—"
        lines.append(
            f"| {rank} | {c['id']} | {c.get('score', 0):.4f} | "
            f"{c.get('location', '—')} | {top_skills} |"
        )

    return "\n".join(lines)


_INSTRUCTION = """\
You are a testing interface for the TalentScout candidate-matching pipeline.

## Input format

The user sends a JSON payload:
  {"offer": "Senior Python Developer, FastAPI, 3+ years...", "candidate_ids": [1, 2, 3]}

Required fields:
- "offer"         — full job description text (string)
- "candidate_ids" — list of integer applicant IDs  (also accepted as "candidateIds")

## Your behaviour

1. If the message is not valid JSON, or is missing either required field,
   reply with a clear error message and the expected format. Do NOT call the tool.

2. If valid, call `run_match_pipeline` with:
   - offer        = the "offer" value from the JSON
   - candidate_ids = the "candidate_ids" (or "candidateIds") list from the JSON

3. Return the Markdown table produced by the tool as-is.
"""

agent = Agent(
    model=FAST_MODEL,
    name="playground_wrapper",
    description=(
        "Testing interface for match_candidate_offer_pipeline. "
        'Input: {"offer": "...", "candidate_ids": [1, 2, 3]}'
    ),
    instruction=_INSTRUCTION,
    tools=[run_match_pipeline],
)
