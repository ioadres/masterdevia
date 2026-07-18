"""Faithfulness metric (LLM-as-judge, DeepEval built-in).

Checks that every claim in the ``actual_output`` is supported by the
``retrieval_context`` (the candidates' CV texts). It catches any unsupported
claim — fabricated skills, experience, trajectory, etc. — that only a reader can
judge. With the matching stage removed, this LLM judge is the primary grounding
check for the justifier's output (the deterministic ``SkillFabricationMetric``,
which read matching evaluations, has been retired).
"""

from __future__ import annotations

from deepeval.metrics import FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM

from evaluation._internal.judge_model import default_judge


def faithfulness_metric(
    model: DeepEvalBaseLLM | None = None, threshold: float = 0.7
) -> FaithfulnessMetric:
    return FaithfulnessMetric(
        model=model or default_judge(),
        threshold=threshold,
    )
