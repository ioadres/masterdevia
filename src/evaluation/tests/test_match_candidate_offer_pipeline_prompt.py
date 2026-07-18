"""Unit tests — 3-agent query prompt contracts.

The single CREATE_QUERIES_PROMPT was split into three focused prompts, one per
agent in the fan-out (precise ∥ semantic -> join -> bonus):

  - PRECISE_QUERY_PROMPT       -> precise_agent  (BM25 lexical)
  - SEMANTIC_QUERY_PROMPT      -> semantic_agent (HyDE hypothetical CV)
  - BONUS_QUERY_PROMPT_TEMPLATE -> bonus_agent   (tie-break, reads precise+semantic)

These tests assert each prompt's contract independently, plus the shared critical
rules (language, grounding, no soft skills) that every isolated call must carry.

No heavy imports needed — the prompt module exports plain string constants — but
the package __init__ pulls in root_agent, so google.adk is pre-mocked.
"""
import sys
from unittest.mock import MagicMock

# ── Pre-mock heavy dependencies ────────────────────────────────────────────
for _m in (
    "google",
    "google.adk",
    "google.adk.workflow",
    "google.adk.agents.readonly_context",
    "google.adk.models",
    "google.adk.models.lite_llm",
    "retrieval.settings",
    "retrieval.hybrid",
    "retrieval.pipeline",
):
    sys.modules.setdefault(_m, MagicMock())

# ── Import ─────────────────────────────────────────────────────────────────
from match_candidate_offer_pipeline.create_queries_agent.prompt import (
    BONUS_QUERY_PROMPT_TEMPLATE,
    PRECISE_QUERY_PROMPT,
    SEMANTIC_QUERY_PROMPT,
)


# ══════════════════════════════════════════════════════════════════════════
# Shared critical rules — every isolated prompt must carry them
# ══════════════════════════════════════════════════════════════════════════


class TestSharedCriticalRules:
    """Language, grounding and soft-skill bans must appear in ALL three prompts."""

    ALL_PROMPTS = None  # set in each test to avoid class-body import ordering

    def _all(self):
        return (PRECISE_QUERY_PROMPT, SEMANTIC_QUERY_PROMPT, BONUS_QUERY_PROMPT_TEMPLATE)

    def test_language_rule_present_in_every_prompt(self):
        for p in self._all():
            assert "SAME language as the job offer" in p, (
                "Every isolated agent prompt must carry the LANGUAGE rule."
            )

    def test_grounding_rule_present_in_every_prompt(self):
        for p in self._all():
            assert "NEVER invent" in p, (
                "Every prompt must carry the GROUNDING anti-hallucination rule."
            )

    def test_no_generic_soft_skills_in_every_prompt(self):
        for p in self._all():
            assert "NO GENERIC SOFT SKILLS" in p, (
                "Every prompt must ban generic soft skills."
            )

    def test_each_prompt_has_json_only_and_final_check(self):
        for p in self._all():
            assert "JSON" in p, "Each prompt must enforce JSON-only output."
            assert "FINAL CHECK" in p, "Each prompt must close with a FINAL CHECK gate."


# ══════════════════════════════════════════════════════════════════════════
# precise_agent prompt
# ══════════════════════════════════════════════════════════════════════════


class TestPreciseQueryPrompt:
    """PRECISE_QUERY_PROMPT must isolate the BM25 lexical contract."""

    def test_declares_single_precise_query_output(self):
        assert '"precise_query"' in PRECISE_QUERY_PROMPT
        assert "<precise_query>" in PRECISE_QUERY_PROMPT
        # It must NOT ask for the other two queries — this is an isolated agent.
        assert "semantic_query" not in PRECISE_QUERY_PROMPT
        assert "bonus_query" not in PRECISE_QUERY_PROMPT

    def test_max_4_items_ceiling(self):
        assert "MAX 4 items" in PRECISE_QUERY_PROMPT

    def test_specialization_rule_with_merged_example(self):
        assert "SPECIALIZATION RULE" in PRECISE_QUERY_PROMPT
        assert "Desarrollador Frontend React" in PRECISE_QUERY_PROMPT

    def test_fixes_trailing_comma_bug(self):
        """The 'Mlops,,,' formatting bug must be explicitly forbidden.

        The single-call prompt produced malformed precise queries with trailing
        empty items. The dedicated prompt must forbid trailing/empty/repeated commas
        and show the exact bad case as a negative example.
        """
        assert "trailing comma" in PRECISE_QUERY_PROMPT.lower() or (
            "trailing/empty items" in PRECISE_QUERY_PROMPT
        ), "precise prompt must forbid trailing/empty comma items"
        assert "Mlops,,," in PRECISE_QUERY_PROMPT, (
            "precise prompt must show the 'Mlops,,,' bad case as a negative example"
        )

    def test_language_rule_in_primacy_zone(self):
        assert "SAME language as the job offer" in PRECISE_QUERY_PROMPT[:600]


# ══════════════════════════════════════════════════════════════════════════
# semantic_agent prompt
# ══════════════════════════════════════════════════════════════════════════


class TestSemanticQueryPrompt:
    """SEMANTIC_QUERY_PROMPT must isolate the HyDE hypothetical-CV contract."""

    def test_declares_hyde_hypothetical_cv(self):
        assert "HYPOTHETICAL CV" in SEMANTIC_QUERY_PROMPT
        assert "HyDE" in SEMANTIC_QUERY_PROMPT
        assert "cleaned, condensed version" not in SEMANTIC_QUERY_PROMPT

    def test_declares_structured_cv_fields(self):
        for field in ('"profile"', '"location"', '"skills"', '"experience"', '"studies"'):
            assert field in SEMANTIC_QUERY_PROMPT, (
                f"semantic prompt must declare the structured field {field}"
            )

    def test_candidate_voice_rule_present(self):
        assert "candidate voice" in SEMANTIC_QUERY_PROMPT.lower()

    def test_no_hallucination_and_vocabulary_rules(self):
        assert "NEVER invent" in SEMANTIC_QUERY_PROMPT
        assert "Preserve the offer's own technical vocabulary" in SEMANTIC_QUERY_PROMPT

    def test_isolated_no_precise_or_bonus_keys(self):
        assert '"precise_query"' not in SEMANTIC_QUERY_PROMPT
        assert '"bonus_query"' not in SEMANTIC_QUERY_PROMPT

    def test_final_check_has_hypothetical_cv_gate(self):
        assert "hypothetical-CV" in SEMANTIC_QUERY_PROMPT[-600:]


# ══════════════════════════════════════════════════════════════════════════
# bonus_agent prompt template
# ══════════════════════════════════════════════════════════════════════════


class TestBonusQueryPromptTemplate:
    """BONUS_QUERY_PROMPT_TEMPLATE must isolate the tie-break contract AND expose
    placeholders the instruction callable fills with precise + semantic + offer."""

    def test_declares_single_bonus_query_output(self):
        assert "bonus_query" in BONUS_QUERY_PROMPT_TEMPLATE
        assert "<bonus_query>" in BONUS_QUERY_PROMPT_TEMPLATE

    def test_targets_nice_to_haves_and_post_rerank_role(self):
        lower = BONUS_QUERY_PROMPT_TEMPLATE.lower()
        assert any(
            t in lower for t in ("nice-to-have", "secondary", "differentiator", "adjacent")
        )
        assert "Post-rerank preference" in BONUS_QUERY_PROMPT_TEMPLATE
        assert "Only reorders" in BONUS_QUERY_PROMPT_TEMPLATE

    def test_forbids_requirement_strength_escalation(self):
        assert "escalation of requirement strength" in BONUS_QUERY_PROMPT_TEMPLATE

    def test_exposes_format_placeholders(self):
        """The template must expose the fields the callable injects from state."""
        for placeholder in ("{precise_query}", "{semantic_skills}", "{offer}"):
            assert placeholder in BONUS_QUERY_PROMPT_TEMPLATE, (
                f"bonus template must expose the {placeholder} placeholder"
            )

    def test_template_formats_without_error(self):
        """Filling the template must not raise (no stray unescaped braces)."""
        rendered = BONUS_QUERY_PROMPT_TEMPLATE.format(
            precise_query="Backend Java",
            semantic_skills="Java, Spring",
            offer="Some offer text",
        )
        assert "Backend Java" in rendered
        assert "Java, Spring" in rendered
        assert "Some offer text" in rendered
        # The JSON braces must survive formatting as literal braces.
        assert '{"bonus_query": "..."}' in rendered

    def test_instructs_no_duplication_of_core(self):
        assert "do not repeat their terms" in BONUS_QUERY_PROMPT_TEMPLATE, (
            "bonus template must instruct the model not to duplicate the core queries"
        )
