"""Centralized model configuration for all agents.

Change models here to switch providers without touching agent code.
Uses the LiteLlm wrapper so the same "provider/model-name" format works
across providers.

LiteLLM model format: "provider/model-name"
  - OpenAI: "openai/gpt-5-nano" (reads OPENAI_API_KEY)
  - Gemini (Google AI Studio): "gemini/gemini-2.0-flash" (reads GEMINI_API_KEY)
  - Anthropic: "anthropic/claude-3-haiku-20240307"

Credentials: OpenAI uses OPENAI_API_KEY from src/.env.
"""

from google.adk.models.lite_llm import LiteLlm

# --- Model definitions ---
#
# gpt-5-nano is a *reasoning* model: by default it burns thousands of hidden
# "reasoning tokens" per call (~38s latency). `reasoning_effort="minimal"`
# disables that extra thinking (~14s, 0 reasoning tokens) — the right tradeoff
# for this pipeline's short, structured query-generation tasks.

# Capable model for reasoning-heavy tasks (evaluation, ranking).
REASONING_MODEL = LiteLlm(model="openai/gpt-5-nano", reasoning_effort="minimal")

# Fast & cheap: simple tasks (query formulation, text formatting).
FAST_MODEL = LiteLlm(model="openai/gpt-5-nano", reasoning_effort="minimal")

# --- Agent model assignments ---

CREATE_QUERIES_MODEL = FAST_MODEL
