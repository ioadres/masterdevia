# TalentScout — Python image shared by the `backend` and `agent` services.
# Same code + deps, different launch command (see docker-compose.yml).
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Use LiteLLM's bundled cost map instead of fetching it from GitHub on every
    # call (that fetch fails behind SSL-inspecting proxies and adds latency).
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    # src/ and src/agents/ must both be importable (nodes import `retrieval.*`,
    # agents import top-level `settings` and `match_candidate_offer_pipeline`).
    PYTHONPATH=/app/src:/app/src/agents

WORKDIR /app

# libgomp1: required at runtime by onnxruntime (pulled in by fastembed).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first (better layer caching). Only the base extras —
# evaluation and indexing are deliberately excluded from the demo image.
COPY pyproject.toml ./
RUN pip install .

# App code.
COPY src ./src
COPY presentation ./presentation

# Ports: 8000 = presentation backend, 8001 = ADK web (agent).
EXPOSE 8000 8001

# Default command runs the presentation backend; the `agent` service overrides
# it with `adk web` in docker-compose.yml.
WORKDIR /app/presentation/backend
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
