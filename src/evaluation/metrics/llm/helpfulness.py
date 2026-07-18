"""Recruiter Helpfulness metric (LLM-as-judge, custom GEval).

Answers a SUBJECTIVE question with no single correct answer -- "can a recruiter
act on this ranking immediately?" -- which is exactly when you reach for an LLM
judge instead of a deterministic check. Reads ``input`` (the query) and
``actual_output`` (the recruiter-facing presentation).
"""

from __future__ import annotations

from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams

from evaluation._internal.judge_model import default_judge

_CRITERIA = (
    "Evaluate whether this candidate ranking response helps a recruiter "
    "make a hiring decision. A helpful response MUST: "
    "1) Clearly state who to interview first and why. "
    "2) List each candidate with their key strengths. "
    "3) Explain trade-offs between candidates. "
    "4) Be structured and scannable (not a wall of text). "
    "A score of 1.0 means the recruiter can immediately act on this. "
    "A score of 0.0 means the response is useless or confusing."
)


def helpfulness_metric(
    model: DeepEvalBaseLLM | None = None, threshold: float = 0.6
) -> GEval:
    return GEval(
        name="Recruiter Helpfulness",
        criteria=_CRITERIA,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        model=model or default_judge(),
        threshold=threshold,
    )
