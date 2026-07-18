# AGENTS.md

Guidance for AI coding agents working on **TalentScout AI**. Human‑oriented context lives in [README.md](README.md); this file is the operational contract for agents.

## Project overview

TalentScout matches a job offer against a pool of candidate CVs and returns the top‑10 ranked candidates. It is a **Google ADK `Workflow`** where three LLM query agents run in parallel, followed by a deterministic hybrid‑retrieval pipeline (Qdrant dense + BM25 → RRF → Cohere rerank → bounded tie‑break).

## Setup commands

```bash
# Create venv, install deps (editable + extras), scaffold src/.env
./scripts/setup.sh            # Linux / macOS
.\scripts\setup.ps1           # Windows PowerShell

# Manual equivalent
python -m venv .venv && . .venv/bin/activate
pip install -e ".[evaluation,indexing]"
cp src/.env.example src/.env  # then fill OPENAI_API_KEY and COHERE_API_KEY
```

Requires Python ≥ 3.11 and a reachable Qdrant instance.

## Run commands

```bash
# Demo backend (FastAPI) → http://localhost:8000  (docs at /docs)
python presentation/backend/run.py

# Agent playground (ADK Web) → http://localhost:8001
adk web --port 8001 src/agents/playground_wrapper

# Full stack via Docker (frontend :8080, backend :8000, agent :8001)
docker compose up --build

# Serve the static frontend for local review
python -m http.server 8931 --directory presentation/frontend
```

## Testing instructions

Run test commands **from `src/`** so `.env`, the `evaluation.*` package and imports resolve correctly. Paths below are relative to `src/`.

```bash
# Unit tests (fast, no external calls)
pytest evaluation/tests/

# Deterministic evals (no token cost)
pytest evaluation/evals/test_deterministic.py
# or: deepeval test run evaluation/evals/test_deterministic.py

# LLM-as-judge evals (COSTS OpenAI tokens — gated)
RUN_LLM_EVALS=1 deepeval test run evaluation/evals/test_llm_judge.py

# End-to-end integration against live services (COSTS tokens — gated)
RUN_SUT_INTEGRATION=1 pytest evaluation/tests/test_system_under_test.py
```

Full evaluation loop (traces → report → judge → report):

```bash
python -m evaluation.runners.run_agent eval_queries
python -m evaluation.report
python -m evaluation.judge_run        # optional, costs tokens
python -m evaluation.report
```

Before finishing a task: from `src/`, run `pytest evaluation/tests/` and the deterministic evals; fix failures. Do **not** run the paid `RUN_LLM_EVALS` / `RUN_SUT_INTEGRATION` suites unless the task explicitly requires it.

## Project layout & import boundaries

Flat, `sys.path`‑based layout. `src/` and `src/agents/` are both on `PYTHONPATH` (set by entrypoints and the Docker image). Local modules are **not** pip‑installed as a distribution — only dependencies are.

- `src/agents/` — the ADK pipeline (demo runtime). Base install only.
- `src/retrieval/` — hybrid search, RRF, reranker, tie‑zone. Imported as `retrieval.*`.
- `src/indexing/` — one‑off corpus indexing. Optional `[indexing]` extra; kept out of the demo image.
- `src/evaluation/` — DeepEval harness. Optional `[evaluation]` extra; kept out of the demo image.
- `presentation/` — FastAPI backend + static frontend.

**Canonical import paths are enforced by boundary tests** (`src/evaluation/tests/test_package_boundary.py`, `test_evals_boundary.py`). Respect them:
- Metrics: import from `evaluation.metrics.deterministic`, not any legacy path.
- Trace store: import from `evaluation._internal.trace_store`, not from `evaluation.runners`.
- Golden datasets live at `evaluation/datasets/goldens/{eval_queries,smoke}.json`.
- `evaluation.field.schema` must export `FieldTrace`, `FieldCandidate`, `FieldRankingEntry`, `FieldRunMetadata`; `evaluation.field.parse_trace` must export `parse_trace`.

## Code style & conventions

- **Python ≥ 3.11**, type‑hinted. Pydantic v2 for all data contracts (`schemas.py`).
- Comments, docstrings, identifiers and config files are written in **English**. Keep it that way.
- Keep the LLM surface small: only the three query agents call the model. Everything after `assemble_queries` must stay **deterministic** — do not introduce model calls into retrieval, fusion, rerank or tie‑break.
- Settings come from `pydantic-settings` (`retrieval/settings.py`, `indexing/settings.py`) reading `.env`, or from `python-dotenv` at entrypoints. Never hardcode credentials or read `os.environ` ad‑hoc.

## Key facts (do not silently change)

- **Model:** `openai/gpt-5-nano` via LiteLLM, `reasoning_effort="minimal"` (`src/agents/settings.py`). Same model for the LLM judge (`src/evaluation/_internal/judge_model.py`).
- **Query agents run in parallel** with a `JoinNode` fan‑in; `bonus_agent` does not read `precise`/`semantic` and generates from the offer alone (`root_agent.py`). This is intentional (~40% faster); the bonus is only a bounded tie‑break.
- **Retrieval constants:** RRF `k=60` (`retrieval/fusion.py`, `retrieval/hybrid.py`), tie‑zone `ε=0.02` (`retrieval/tie_zone.py`), dense dim `1024` DOT (`indexing/vector_store.py`).
- **Models:** Cohere `embed-multilingual-v3.0` (dense), `rerank-multilingual-v3.0` (rerank), FastEmbed `Qdrant/bm25` (sparse).
- **Qdrant collection:** `candidates`. Corpus = **4,731** records; demo/eval default pool = **4,001**.
- If you change any constant above, update `README.md` and any affected report/presentation copy in the same change.

## Gotchas

- `COHERE_API_KEY` has **no default** — `retrieval.settings.Settings()` raises at *import* time if it's missing, before any query runs.
- `adk web` must target `src/agents/playground_wrapper`, not `src/agents/` — the raw workflow is a `BaseNode`, not a `BaseAgent`, and breaks ADK's loader.
- `.env` loaders use `override=True` — `src/.env` wins over stale shell vars (e.g. a leftover `GEMINI_API_KEY`).
- Docs live in `docs/`, `README.md`, `AGENTS.md`, `src/evaluation/README.md` and `presentation/README.md`. Keep them in sync with the code — if a doc and the code disagree, the code wins; fix the doc in the same change.
- LiteLLM cost‑map fetch fails behind SSL‑inspecting proxies; set `LITELLM_LOCAL_MODEL_COST_MAP=True` (already set in the Docker image).

## Commit & PR conventions

- Conventional commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`). No AI attribution or `Co-Authored-By` trailers.
- Keep changes reviewable: code + its tests + doc updates in the same commit.
- Never commit `src/.env` or any real key — only `src/.env.example` belongs in version control.
