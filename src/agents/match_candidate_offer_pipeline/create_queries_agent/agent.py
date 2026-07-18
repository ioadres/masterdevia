import sys
from pathlib import Path

from google.adk import Agent
from google.adk.agents.readonly_context import ReadonlyContext

# ADK may load this module as a top-level package (create_queries_agent.agent),
# so we ensure src/agents is on sys.path before importing sibling packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from .prompt import (
    BONUS_QUERY_PROMPT_TEMPLATE,
    PRECISE_QUERY_PROMPT,
    SEMANTIC_QUERY_PROMPT,
)
from match_candidate_offer_pipeline.schemas import (
    BonusQuery,
    HypotheticalCV,
    PreciseQuery,
)
from settings import CREATE_QUERIES_MODEL

# ── State keys (output_key targets) ───────────────────────────────────────────
# Each agent stores its structured output (a dict, via model_dump) under these
# keys. They are intentionally distinct from the string state keys that
# search_parallel_node writes later ("precise_query"/"semantic_query"), so the
# per-agent dict outputs never clash with the downstream assembled strings.
PRECISE_STATE_KEY = "precise_result"
SEMANTIC_STATE_KEY = "semantic_result"
BONUS_STATE_KEY = "bonus_result"


# ══════════════════════════════════════════════════════════════════════════
# 1/3 — precise_agent: BM25 lexical branch
# ══════════════════════════════════════════════════════════════════════════
precise_agent = Agent(
    model=CREATE_QUERIES_MODEL,
    name="precise_agent",
    description="Produces the precise BM25 lexical query from a job offer.",
    instruction=PRECISE_QUERY_PROMPT,
    output_schema=PreciseQuery,
    output_key=PRECISE_STATE_KEY,
)


# ══════════════════════════════════════════════════════════════════════════
# 2/3 — semantic_agent: HyDE dense branch (emits HypotheticalCV directly)
# ══════════════════════════════════════════════════════════════════════════
semantic_agent = Agent(
    model=CREATE_QUERIES_MODEL,
    name="semantic_agent",
    description="Produces the HyDE hypothetical CV (dense recall) from a job offer.",
    instruction=SEMANTIC_QUERY_PROMPT,
    output_schema=HypotheticalCV,
    output_key=SEMANTIC_STATE_KEY,
)


# ══════════════════════════════════════════════════════════════════════════
# 3/3 — bonus_agent: tie-break branch, gated behind precise + semantic
# ══════════════════════════════════════════════════════════════════════════
def _bonus_instruction(ctx: ReadonlyContext) -> str:
    """Build the bonus prompt from state, injecting the core queries when present.

    bonus_agent now runs in the parallel fan-out alongside precise_agent and
    semantic_agent, so their outputs are usually NOT yet in state. This reads them
    defensively: when absent, the de-dup context falls back to "(none)" and the
    model generates the bonus query purely from the offer. The bonus query is only a
    bounded post-rerank tie-break, so skipping de-dup has minimal impact.
    """
    state = ctx.state
    offer = state.get("offer", "") or ""

    precise_result = state.get(PRECISE_STATE_KEY) or {}
    precise_query = precise_result.get("precise_query", "") if isinstance(
        precise_result, dict
    ) else ""

    semantic_result = state.get(SEMANTIC_STATE_KEY) or {}
    semantic_skills = (
        semantic_result.get("skills", []) if isinstance(semantic_result, dict) else []
    )
    semantic_skills_text = ", ".join(semantic_skills) if semantic_skills else "(none)"

    return BONUS_QUERY_PROMPT_TEMPLATE.format(
        precise_query=precise_query or "(none)",
        semantic_skills=semantic_skills_text,
        offer=offer,
    )


bonus_agent = Agent(
    model=CREATE_QUERIES_MODEL,
    name="bonus_agent",
    description="Produces the bonus tie-break query using the precise + semantic outputs.",
    instruction=_bonus_instruction,
    output_schema=BonusQuery,
    output_key=BONUS_STATE_KEY,
    # No offer text of its own to react to — its instruction already embeds the
    # offer and the sibling outputs read from state.
    include_contents="none",
)
