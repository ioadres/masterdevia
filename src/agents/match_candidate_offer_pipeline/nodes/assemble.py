"""ADK node: deterministic assembly of the three per-agent outputs.

precise_agent, semantic_agent, and bonus_agent each store a structured dict in
state (via output_key). This node reads those three dicts and rebuilds the
SearchQueries payload that the rest of the pipeline already expects, so the
downstream interface (search_parallel_node, rerank_node, bonus_adjust_node,
trace, presentation) stays unchanged.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from google.adk import Event

from ..create_queries_agent.agent import (
    BONUS_STATE_KEY,
    PRECISE_STATE_KEY,
    SEMANTIC_STATE_KEY,
)
from ..schemas import HypotheticalCV, SearchQueries


def _as_dict(value) -> dict:
    """Coerce a state value to a dict; tolerate None / non-dict from empty runs."""
    return value if isinstance(value, dict) else {}


async def assemble_queries_node(
    node_input=None,
    precise_result: dict | None = None,
    semantic_result: dict | None = None,
    bonus_result: dict | None = None,
) -> Event:
    """Merge the three agent outputs (read from state) into one SearchQueries.

    Parameters bound by ADK from state:
    - precise_result:  state["precise_result"]  -> {"precise_query": "..."}
    - semantic_result: state["semantic_result"] -> HypotheticalCV fields
    - bonus_result:    state["bonus_result"]    -> {"bonus_query": "..."}

    node_input is the bonus_agent output (this node runs right after it) and is
    intentionally ignored — all three pieces are read from state for symmetry.
    """
    precise = _as_dict(precise_result)
    semantic = _as_dict(semantic_result)
    bonus = _as_dict(bonus_result)

    queries = SearchQueries(
        precise_query=precise.get("precise_query", ""),
        semantic_query=HypotheticalCV(**semantic),
        bonus_query=bonus.get("bonus_query", ""),
    )

    # Forward as node_input to search_parallel_node (unchanged downstream contract).
    return Event(output=queries)
