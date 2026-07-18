"""RED → GREEN: importability boundary for evals sub-package.

These tests verify that the three eval modules are importable from the new
canonical path. They FAIL until the eval files are created under
``evaluation/evals/``.
"""
from __future__ import annotations

import importlib


def test_test_deterministic_is_importable() -> None:
    """evaluation.evals.test_deterministic must be importable."""
    mod = importlib.import_module(
        "evaluation.evals.test_deterministic"
    )
    assert mod is not None


def test_test_llm_judge_is_importable() -> None:
    """evaluation.evals.test_llm_judge must be importable."""
    mod = importlib.import_module(
        "evaluation.evals.test_llm_judge"
    )
    assert mod is not None


def test_test_robustness_is_importable() -> None:
    """evaluation.evals.test_robustness must be importable."""
    mod = importlib.import_module(
        "evaluation.evals.test_robustness"
    )
    assert mod is not None
