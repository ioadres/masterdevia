"""Tests for _internal/judge_model.py — LLM judge factory.

RED phase: these tests drive:
  - default_judge() returns a DeepEvalBaseLLM instance
  - the returned judge exposes get_model_name()

Import under test:
    from evaluation._internal.judge_model import default_judge
"""

from __future__ import annotations

from deepeval.models import DeepEvalBaseLLM

from evaluation._internal.judge_model import default_judge


def test_default_judge_returns_deepeval_base_llm():
    """default_judge() must return a DeepEvalBaseLLM instance."""
    judge = default_judge()
    assert isinstance(judge, DeepEvalBaseLLM)


def test_default_judge_has_model_name():
    """The judge must expose a non-empty model name via get_model_name()."""
    judge = default_judge()
    name = judge.get_model_name()
    assert isinstance(name, str)
    assert len(name) > 0
