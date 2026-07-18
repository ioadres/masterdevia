"""Unit tests for the justifier_agent module.

Verify the agent is wired correctly:
- Has the right output_key and schema
- Has a valid after_model_callback
- Prompt includes the required instructions (no reorder, cite CV evidence, JSON only)
"""

import json

import pytest

pytest.importorskip("bk", reason="bk.candidate_pipeline not installed in this environment")


class TestJustifierAgentWiring:
    def test_agent_is_importable(self):
        from bk.candidate_pipeline.justifier_agent import justifier_agent
        assert justifier_agent is not None

    def test_agent_has_correct_output_key(self):
        from bk.candidate_pipeline.justifier_agent import justifier_agent
        assert justifier_agent.output_key == "comparison_results"

    def test_agent_has_correct_name(self):
        from bk.candidate_pipeline.justifier_agent import justifier_agent
        assert justifier_agent.name == "justifier_agent"

    def test_agent_has_after_model_callback(self):
        from bk.candidate_pipeline.justifier_agent import justifier_agent
        assert justifier_agent.after_model_callback is not None


class TestJustifierPrompt:
    def test_prompt_contains_no_reorder_instruction(self):
        from bk.candidate_pipeline.justifier_agent.prompt import build_justifier_prompt
        from bk.candidate_pipeline.schemas import JustificationOutput
        prompt = build_justifier_prompt(JustificationOutput.model_json_schema())
        assert "MUST NOT reorder" in prompt or "NOT reorder" in prompt or "never reorder" in prompt.lower()

    def test_prompt_contains_cv_evidence_instruction(self):
        from bk.candidate_pipeline.justifier_agent.prompt import build_justifier_prompt
        from bk.candidate_pipeline.schemas import JustificationOutput
        prompt = build_justifier_prompt(JustificationOutput.model_json_schema())
        assert "CV" in prompt or "cv" in prompt.lower()

    def test_prompt_contains_json_instruction(self):
        from bk.candidate_pipeline.justifier_agent.prompt import build_justifier_prompt
        from bk.candidate_pipeline.schemas import JustificationOutput
        prompt = build_justifier_prompt(JustificationOutput.model_json_schema())
        assert "JSON" in prompt

    def test_prompt_embeds_schema(self):
        from bk.candidate_pipeline.justifier_agent.prompt import build_justifier_prompt
        from bk.candidate_pipeline.schemas import JustificationOutput
        schema = JustificationOutput.model_json_schema()
        prompt = build_justifier_prompt(schema)
        # The schema title or a key field name must appear in the prompt
        assert "JustificationOutput" in prompt or "ranking" in prompt

    def test_prompt_contains_requirements_placeholder(self):
        """The {requirements} placeholder must be in the prompt for ADK state substitution."""
        from bk.candidate_pipeline.justifier_agent.prompt import build_justifier_prompt
        from bk.candidate_pipeline.schemas import JustificationOutput
        prompt = build_justifier_prompt(JustificationOutput.model_json_schema())
        assert "{requirements}" in prompt

    def test_prompt_enforces_anonymization(self):
        """The prompt must forbid names/demographics and require 'Candidate <id>'.

        Prevents name-based bias AND the name-hallucination seen in the live run
        (the model invented 'Joshua Trujillo' for candidate 421).
        """
        from bk.candidate_pipeline.justifier_agent.prompt import build_justifier_prompt
        from bk.candidate_pipeline.schemas import JustificationOutput
        prompt = build_justifier_prompt(JustificationOutput.model_json_schema())
        lower = prompt.lower()
        # Forbids inventing a name / demographic attribute
        assert "name" in lower and ("never" in lower or "not" in lower)
        # Requires referring by Candidate <id>
        assert "Candidate <id>" in prompt or "anonymized" in lower
