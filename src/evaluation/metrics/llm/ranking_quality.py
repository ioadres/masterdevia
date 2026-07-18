"""Ranking Justification Quality metric (LLM-as-judge, custom GEval).

Judges whether the ranking's justifications are specific, differentiated and
internally consistent -- a subjective quality with no single correct answer, so
an LLM judge is the right tool. Reads ``input`` and ``actual_output``.
"""

from __future__ import annotations

from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams

from evaluation._internal.judge_model import default_judge

_CRITERIA = (
    "Evaluate whether the candidate ranking has clear, specific justifications. "
    "A good ranking MUST: "
    "1) Differentiate between candidates (not copy-paste the same reason). "
    "2) Reference specific skills or experience as evidence. "
    "3) Justify WHY #1 is better than #2 (not just list strengths). "
    "4) Be internally consistent (a candidate with more skill gaps shouldn't rank higher). "
    "A score of 1.0 means every ranking position is clearly justified with evidence. "
    "A score of 0.0 means rankings are arbitrary or contradictory."
)


def ranking_quality_metric(
    model: DeepEvalBaseLLM | None = None, threshold: float = 0.5
) -> GEval:
    return GEval(
        name="Ranking Justification Quality",
        criteria=_CRITERIA,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        model=model or default_judge(),
        threshold=threshold,
    )
