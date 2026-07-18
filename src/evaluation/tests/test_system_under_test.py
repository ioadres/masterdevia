"""Unit tests for the system-under-test wiring.

These do NOT call the real agent -- no credentials or live services needed.
They verify the testable contract of the SUT module. The real end-to-end smoke
test is guarded behind ``RUN_SUT_INTEGRATION=1`` because it costs money and
needs live Gemini/Cohere/Qdrant access.
"""

import asyncio
import inspect
import os

import pytest

from evaluation.system_under_test import normalize_query, run_query


class TestNormalizeQuery:
    """The empty-query fallback is the only pure logic in the SUT -- pin it."""

    def test_empty_string_falls_back_to_placeholder(self):
        assert normalize_query("") == "empty query"

    def test_non_empty_query_is_unchanged(self):
        assert normalize_query("busco dev React") == "busco dev React"

    def test_whitespace_is_preserved(self):
        # Only a truly empty string falls back; a space is a real (odd) input.
        assert normalize_query(" ") == " "


def test_run_query_is_coroutine_function():
    """The Phase 1 runner awaits this; it must stay async."""
    assert inspect.iscoroutinefunction(run_query)


@pytest.mark.skipif(
    os.getenv("RUN_SUT_INTEGRATION") != "1",
    reason="Set RUN_SUT_INTEGRATION=1 to run the real pipeline (costs money, needs services).",
)
def test_run_query_returns_state_dict():
    """End-to-end smoke: one real query must yield a populated state dict."""
    state, error = asyncio.run(
        run_query("busco desarrollador React frontend junior para trabajo remoto")
    )
    assert isinstance(state, dict)
    assert "requirements" in state or "candidates" in state
