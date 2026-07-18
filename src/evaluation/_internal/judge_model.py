"""LiteLLM-backed judge model for the LLM-as-judge metrics.

Adapts any LiteLLM-supported model (Gemini, Claude, ...) to DeepEval's
``DeepEvalBaseLLM`` interface. Constructing a judge is cheap and
credential-free -- credentials are only used when the judge actually
``generate``s during a metric's ``measure()``.
"""

from __future__ import annotations

import asyncio
import logging
import time

import litellm
from deepeval.models import DeepEvalBaseLLM

DEFAULT_JUDGE_MODEL = "openai/gpt-5-nano"

_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF  = [1, 3, 7]  # seconds between attempts

logger = logging.getLogger(__name__)

# Errors that are safe to retry (transient).
_RETRYABLE = (
    litellm.APIConnectionError,
    litellm.Timeout,
    litellm.ServiceUnavailableError,
    litellm.RateLimitError,
)


class LiteLLMJudge(DeepEvalBaseLLM):
    """DeepEval judge model powered by LiteLLM (any provider).

    Retry policy
    ------------
    Transient errors (connection, timeout, throttle) are retried up to
    ``_RETRY_ATTEMPTS`` times with exponential backoff.
    """

    def __init__(self, model: str = DEFAULT_JUDGE_MODEL):
        self._model_name = model
        super().__init__(model=model)

    def load_model(self):
        return self._model_name

    def _completion_kwargs(self, prompt: str, schema) -> dict:
        kwargs = {
            "model": self._model_name,
            "messages": [{"role": "user", "content": prompt}],
            # gpt-5-nano is a reasoning model; "minimal" skips the slow hidden
            # reasoning pass. Ignored by non-reasoning models (drop_params).
            "reasoning_effort": "minimal",
            "drop_params": True,
        }
        if schema:
            kwargs["response_format"] = schema
        return kwargs

    def generate(self, prompt: str, schema=None) -> str:
        last_exc: Exception | None = None
        for attempt, wait in enumerate(
            _RETRY_BACKOFF[:_RETRY_ATTEMPTS], start=1
        ):
            try:
                response = litellm.completion(
                    **self._completion_kwargs(prompt, schema)
                )
                return response.choices[0].message.content
            except _RETRYABLE as exc:
                last_exc = exc
                logger.warning(
                    "Judge call attempt %d/%d failed (%s). Retrying in %ds…",
                    attempt, _RETRY_ATTEMPTS, exc, wait,
                )
                time.sleep(wait)
        raise RuntimeError(
            f"Judge call failed after {_RETRY_ATTEMPTS} attempts."
        ) from last_exc

    async def a_generate(self, prompt: str, schema=None) -> str:
        last_exc: Exception | None = None
        for attempt, wait in enumerate(
            _RETRY_BACKOFF[:_RETRY_ATTEMPTS], start=1
        ):
            try:
                response = await litellm.acompletion(
                    **self._completion_kwargs(prompt, schema)
                )
                return response.choices[0].message.content
            except _RETRYABLE as exc:
                last_exc = exc
                logger.warning(
                    "Judge call attempt %d/%d failed (%s). Retrying in %ds…",
                    attempt, _RETRY_ATTEMPTS, exc, wait,
                )
                await asyncio.sleep(wait)
        raise RuntimeError(
            f"Judge call failed after {_RETRY_ATTEMPTS} attempts."
        ) from last_exc

    def get_model_name(self) -> str:
        return self._model_name


def default_judge() -> LiteLLMJudge:
    """Return a judge on the default model. Used by the metric factories."""
    return LiteLLMJudge(DEFAULT_JUDGE_MODEL)
