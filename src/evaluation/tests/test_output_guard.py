"""Unit tests for output_guard constants and functions.

Tests that EMPTY_JUSTIFICATION_JSON is a valid JustificationOutput,
and that parse_or_none and replace_if_invalid behave correctly.
"""

import pytest

pytest.importorskip("bk", reason="bk.candidate_pipeline not installed in this environment")

from bk.candidate_pipeline.output_guard import (
    EMPTY_JUSTIFICATION_JSON,
    EMPTY_SEARCHQUERY_JSON,
    replace_if_invalid,
    parse_or_none,
)
from bk.candidate_pipeline.schemas import (
    JustificationOutput,
    SearchQuery,
)


class TestEmptyJustificationJson:
    def test_constant_is_valid_justification_output(self):
        """EMPTY_JUSTIFICATION_JSON must parse as a valid JustificationOutput."""
        output = JustificationOutput.model_validate_json(EMPTY_JUSTIFICATION_JSON)
        assert isinstance(output, JustificationOutput)
        assert output.ranking == []

    def test_constant_is_a_string(self):
        assert isinstance(EMPTY_JUSTIFICATION_JSON, str)

    def test_summary_is_non_empty(self):
        output = JustificationOutput.model_validate_json(EMPTY_JUSTIFICATION_JSON)
        assert len(output.summary) > 0


class TestEmptySearchQueryJson:
    """Guard: existing constant still works after refactor."""

    def test_constant_parses_as_search_query(self):
        sq = SearchQuery.model_validate_json(EMPTY_SEARCHQUERY_JSON)
        assert sq.query == ""
        assert sq.top_k == 5


class TestReplaceIfInvalid:
    def test_valid_json_returns_none(self):
        """No replacement when response is already valid JSON."""
        from google.adk.models import LlmResponse
        from google.genai import types
        valid_json = JustificationOutput(
            ranking=[], summary="ok"
        ).model_dump_json()
        response = LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=valid_json)])
        )
        result = replace_if_invalid(JustificationOutput, EMPTY_JUSTIFICATION_JSON, llm_response=response)
        assert result is None

    def test_invalid_json_returns_fallback(self):
        """Prose response triggers replacement with fallback JSON."""
        from google.adk.models import LlmResponse
        from google.genai import types
        prose = "I think candidate 1 is the best choice for this role."
        response = LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=prose)])
        )
        result = replace_if_invalid(JustificationOutput, EMPTY_JUSTIFICATION_JSON, llm_response=response)
        assert result is not None
        fallback_text = result.content.parts[0].text
        parsed = JustificationOutput.model_validate_json(fallback_text)
        assert parsed.ranking == []


class TestParseOrNone:
    def test_dict_input_parses(self):
        data = {"ranking": [], "summary": "ok"}
        result = parse_or_none(data, JustificationOutput)
        assert result is not None
        assert result.ranking == []

    def test_invalid_dict_returns_none(self):
        result = parse_or_none({"bad_field": "value"}, SearchQuery)
        assert result is None

    def test_none_input_returns_none(self):
        assert parse_or_none(None, JustificationOutput) is None
