# TalentScout AI

> MultiQuery Hybrid RAG for candidate–offer matching — an agentic query‑expansion front‑end over a deterministic hybrid retrieval pipeline.

TalentScout takes a **job offer** and a **pool of candidate CVs** and returns the **top‑10 candidates ranked by relevance**. A small LLM agent expands the offer into three complementary search queries; everything downstream — hybrid vector + BM25 search, Reciprocal Rank Fusion, cross‑encoder reranking and a bounded tie‑break — is deterministic and auditable.

Built as a Master's thesis project (Máster en Desarrollo con IA). Author: **Andrés García**.

---

## Table of contents

- [Project links](#project-links)
- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Running the pieces](#running-the-pieces)
- [Evaluation](#evaluation)
- [Docker](#docker)
- [Documentation](#documentation)

---

## Project links

| Resource | Location |
|----------|----------|
| Source code (GitHub) | [github.com/ioadres/masterdevia](https://github.com/ioadres/masterdevia) |
| Interactive presentation (slides) | [`presentation/frontend/index.html`](presentation/frontend/index.html) — open in a browser, or serve with `python -m http.server 8931 --directory presentation/frontend` |
| Evaluation report | [`presentation/frontend/evaluation-report.html`](presentation/frontend/evaluation-report.html) |
| Live deployment | N/A — run locally via Docker (see [Docker](#docker)) |

> **Test credentials:** N/A — TalentScout has no login; the demo UI and the API are open.

---

## What it does

Recruiters lose hours filtering CVs with boolean searches that miss context: *"5 years of microservices in Java"* won't surface the engineer who spent 6 years building distributed APIs with Spring Boot, because the keywords don't match even though the profile does.

TalentScout attacks that gap with **query expansion + hybrid retrieval**:

1. An LLM agent rewrites the offer into three queries — `precise` (exact keywords for BM25), `semantic` (a HyDE hypothetical CV for dense matching) and `bonus` (nice‑to‑haves for tie‑breaking).
2. Hybrid search runs dense + sparse retrieval over Qdrant and fuses the branches with RRF.
3. A Cohere cross‑encoder reranks the fused pool.
4. A bounded tie‑break nudges ranking within a small score epsilon using the `bonus` signal.

The output is a ranked list of 10 candidates, each with a relevance score, detected skills, location and a CV excerpt.

---

## Architecture

The pipeline is a **Google ADK `Workflow`** (`match_candidate_offer_pipeline`). The three query agents run **in parallel** (fan‑out) and a `JoinNode` waits for all three (fan‑in) before the deterministic stages begin.

```
                       ┌─────────────────┐
                       │  save_request   │  offer + candidate_ids → state
                       └────────┬────────┘
              ┌─────────────────┼─────────────────┐   fan-out (parallel)
              ▼                 ▼                 ▼
        precise_agent    semantic_agent     bonus_agent      ← LLM (gpt-5-nano)
              └─────────────────┼─────────────────┘
                       ┌────────▼────────┐
                       │  join_queries   │  fan-in (JoinNode)
                       └────────┬────────┘
                       ┌────────▼────────┐
                       │ assemble_queries│  deterministic merge → SearchQueries
                       └────────┬────────┘
                       ┌────────▼────────┐
                       │ search_parallel │  hybrid dense+sparse → RRF (k=60)
                       └────────┬────────┘
                       ┌────────▼────────┐
                       │     rerank      │  Cohere cross-encoder → top 10
                       └────────┬────────┘
                       ┌────────▼────────┐
                       │  bonus_adjust   │  tie-break within ε=0.02
                       └─────────────────┘
```

**Design note:** `bonus_agent` runs inside the parallel fan‑out (not after the other two). This collapses two sequential LLM stages into one (~40% faster). The tradeoff: `bonus` generates purely from the offer and does not read `precise`/`semantic` from state to de‑duplicate — acceptable because it only feeds a bounded post‑rerank tie‑break. See `src/agents/match_candidate_offer_pipeline/root_agent.py`.

---

## Tech stack

| Layer | Technology |
|------|-----------|
| Orchestration | Google ADK ≥ 2.1.0 (`Workflow`, `Agent`, `JoinNode`) |
| LLM | `openai/gpt-5-nano` via LiteLLM, `reasoning_effort="minimal"` |
| Dense embeddings | Cohere `embed-multilingual-v3.0` (1024‑d, DOT distance) |
| Sparse / BM25 | FastEmbed `Qdrant/bm25` (IDF modifier) |
| Reranking | Cohere `rerank-multilingual-v3.0` |
| Vector DB | Qdrant — hybrid search, RRF `k=60` |
| Fusion / tie‑break | RRF (`k=60`, top‑k 10) + tie‑zone (`ε=0.02`) |
| Data contracts | Pydantic v2 |
| Demo backend | FastAPI + Uvicorn |
| Evaluation | DeepEval (deterministic metrics + LLM‑as‑judge) |
| Runtime | Python ≥ 3.11 (Docker image: 3.13‑slim) |

The indexed corpus (`src/indexing/collab/data/candidates.json`) holds **4,731** candidate records. The demo and evaluation default to an effective pool of **4,001** candidates.

---

## Repository layout

```
TalentScout/
├── src/
│   ├── agents/                 # ADK agent pipeline (the demo runtime)
│   │   ├── settings.py         # model config (gpt-5-nano via LiteLLM)
│   │   ├── match_candidate_offer_pipeline/
│   │   │   ├── root_agent.py   # the Workflow: fan-out → join → deterministic stages
│   │   │   ├── create_queries_agent/   # precise / semantic / bonus agents
│   │   │   ├── nodes/          # assemble, search, rerank, bonus_adjust
│   │   │   └── schemas.py      # Pydantic request/response contracts
│   │   └── playground_wrapper/ # ADK Web wrapper (exposes the pipeline as a tool)
│   ├── retrieval/              # hybrid search, RRF fusion, reranker, tie-zone
│   ├── indexing/               # one-off corpus indexing into Qdrant
│   ├── evaluation/             # DeepEval harness (metrics, runners, reports)
│   └── .env.example            # single source of truth for all credentials
├── presentation/              # interactive thesis demo (FastAPI + static HTML)
│   ├── backend/               # FastAPI API (POST /api/match)
│   └── frontend/              # self-contained index.html
├── scripts/                   # setup.sh / setup.ps1 (venv + install + .env)
├── docs/                      # architecture, evaluation, quickstart
├── Dockerfile                 # shared image for backend + agent services
├── docker-compose.yml         # frontend :8080 · backend :8000 · agent :8001
└── pyproject.toml             # deps + optional extras [evaluation] [indexing] [dev]
```

> **Layout note:** this is a flat, `sys.path`‑based layout. `src/` and `src/agents/` are both added to `PYTHONPATH` by the entrypoints and the Docker image. Local modules are **not** installed as an importable distribution — only the dependency set is.

---

## Quick start

**Docker Compose is the recommended way to run TalentScout.** It builds and starts the whole demo stack (frontend, backend and agent) with a single command — see the [Docker](#docker) section for ports and details.

### ▶ Start it with one command

```bash
docker compose up --build
```

Then open **http://localhost:8080** in your browser.

---

Prerequisites: **Docker** + **Docker Compose**, a reachable **Qdrant** (local or Qdrant Cloud), and API keys for **OpenAI** and **Cohere**.

```bash
# 1. Provide your keys
cp src/.env.example src/.env     # then edit: OPENAI_API_KEY and COHERE_API_KEY are required

# 2. Build and start the full stack
docker compose up --build
#    frontend → http://localhost:8080
#    backend  → http://localhost:8000  (docs at /docs)
#    agent    → http://localhost:8001

# 3. Open the demo in your browser
#    Go to http://localhost:8080 (the frontend serves presentation/frontend/index.html)
```

> First run only: index the corpus into Qdrant before matching — see ["Running the pieces" → Indexing](#indexing).

<details>
<summary><strong>Alternative: run locally without Docker</strong></summary>

Prerequisites: **Python ≥ 3.11**, a running **Qdrant**, and the same API keys.

```bash
# 1. Create the venv, install deps and scaffold src/.env
./scripts/setup.sh          # Linux / macOS
# .\scripts\setup.ps1       # Windows PowerShell

# 2. Fill in your keys
#    Edit src/.env → OPENAI_API_KEY and COHERE_API_KEY are required

# 3. (First run only) index the corpus into Qdrant
#    See "Running the pieces" → Indexing

# 4. Start the demo backend
python presentation/backend/run.py     # → http://localhost:8000  (docs at /docs)

# 5. Open the frontend
#    Serve presentation/frontend/ and open index.html
python -m http.server 8931 --directory presentation/frontend
```

The setup scripts create `.venv`, upgrade pip, install `-e ".[evaluation,indexing]"`, and copy `src/.env.example` → `src/.env` if it's missing.

</details>

---

## Configuration

All credentials live in **`src/.env`** (git‑ignored). Copy `src/.env.example` and fill it in. Loaders use `override=True`, so `src/.env` wins over stale shell variables.

| Variable | Required | Default | Purpose |
|----------|:--------:|---------|---------|
| `OPENAI_API_KEY` | ✅ | — | LiteLLM for the query agents **and** the LLM‑as‑judge |
| `COHERE_API_KEY` | ✅ | — | Dense embeddings + reranker. **No default** — `Settings()` raises at import if missing |
| `QDRANT_URL` | — | `http://localhost:6333` | Qdrant endpoint (local or Cloud) |
| `QDRANT_API_KEY` | — | `""` | Empty for local Qdrant; required for Qdrant Cloud |
| `COHERE_API_URL` | — | `""` | Custom Cohere base URL (proxy/gateway only) |
| `SSL_VERIFY` | — | `False` | TLS verification for retrieval HTTP clients |
| `RUN_LLM_EVALS` | — | off | Gate the paid LLM‑as‑judge tests |
| `RUN_SUT_INTEGRATION` | — | off | Gate the live end‑to‑end integration test |
| `DEEPEVAL_TELEMETRY_OPT_OUT` | — | off | Silence DeepEval telemetry noise |

---

## Running the pieces

### Demo backend (FastAPI)

```bash
python presentation/backend/run.py     # runs uvicorn main:app --reload --port 8000
```

`POST http://localhost:8000/api/match`

```json
{ "offer": "Senior Backend Developer...", "candidate_ids": null }
```

`candidate_ids: null` uses the full default pool (4,001). Response contains the ranked `candidates`, the generated `queries` (`precise` / `semantic` / `bonus`) and totals.

### Agent playground (ADK Web)

```bash
adk web --port 8001 src/agents/playground_wrapper
```

Points ADK at `playground_wrapper` on purpose — the raw `match_candidate_offer_pipeline` is a `BaseNode` (not a `BaseAgent`) and would break ADK's agent loader.

### Indexing

The corpus is indexed into the Qdrant `candidates` collection (1024‑d dense + `Qdrant/bm25` sparse). Indexing is invoked programmatically via `IndexingPipeline.run(candidates)` — there is no CLI entrypoint yet. Requires the `[indexing]` extra.

---

## Evaluation

The `src/evaluation/` harness runs deterministic checks and LLM‑as‑judge metrics over recorded agent traces. Run commands **from `src/`** so `.env` and the `evaluation.*` imports resolve correctly.

```bash
# 1. Run the agent and record traces
python -m evaluation.runners.run_agent eval_queries

# 2. Generate the deterministic report (report.json + report.html)
python -m evaluation.report

# 3. (Optional, costs tokens) run the LLM judge
python -m evaluation.judge_run

# 4. Regenerate the report with LLM scores included
python -m evaluation.report
```

Per‑run outputs land in `src/evaluation/reports/runs/<run_id>/results/` (`report.html`, `report.json`, `llm_results.json`), with traces under `runs/<run_id>/traces/`; the cross‑run dashboard is `src/evaluation/reports/index.html`.

**Deterministic metrics** (no cost, exact): only‑ranks‑retrieved‑candidates, retrieval‑reaches‑tagged‑candidates, ranking‑prioritizes‑tagged‑candidates, no‑forbidden‑terms‑in‑output. (A fifth, ranked‑candidates‑match‑expected‑skills, exists as an auxiliary metric outside the canonical report loop.)
**LLM‑as‑judge** (non‑deterministic, `openai/gpt-5-nano`): faithfulness, helpfulness, ranking‑quality. Treat these as trend signals, not exact facts.

Unit tests, from `src/`: `pytest evaluation/tests/`.

---

## Docker

```bash
docker compose up --build
```

| Service | Port | What |
|---------|------|------|
| `frontend` | 8080 | Static presentation (nginx) |
| `backend` | 8000 | FastAPI presentation API |
| `agent` | 8001 | ADK Web / playground |

`src/.env` is bind‑mounted read‑only into the Python services, so you can rotate keys without rebuilding.

---

## Documentation

- **[docs/quickstart.md](docs/quickstart.md)** — get it running locally.
- **[docs/architecture.md](docs/architecture.md)** — the pipeline in depth.
- **[docs/evaluation.md](docs/evaluation.md)** — run and read the eval harness.
- **[AGENTS.md](AGENTS.md)** — build, test and convention guide for AI coding agents.
- **[src/evaluation/README.md](src/evaluation/README.md)** — evaluation harness reference.
- **[presentation/README.md](presentation/README.md)** — the interactive demo.
