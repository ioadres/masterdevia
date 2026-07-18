# Quickstart

Get TalentScout running locally. Estimated time: ~10 minutes once you have the API keys.

## Prerequisites

- **Python ≥ 3.11**
- A reachable **Qdrant** instance — local (Docker) or Qdrant Cloud
- API keys for **OpenAI** and **Cohere**

Spin up a local Qdrant if you don't have one:

```bash
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

## 1. Install

```bash
./scripts/setup.sh          # Linux / macOS
# .\scripts\setup.ps1       # Windows PowerShell
```

This creates `.venv`, upgrades pip, installs the project in editable mode with the `[evaluation,indexing]` extras, and copies `src/.env.example` → `src/.env` if it's missing.

Manual equivalent:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[evaluation,indexing]"
cp src/.env.example src/.env
```

## 2. Configure credentials

Edit **`src/.env`**. The two required values:

```dotenv
OPENAI_API_KEY=sk-...      # LiteLLM: query agents + LLM judge
COHERE_API_KEY=...         # dense embeddings + reranker (no default — crashes at import if missing)
```

`QDRANT_URL` defaults to `http://localhost:6333`; leave `QDRANT_API_KEY` empty for local Qdrant. Full table in [../README.md#configuration](../README.md#configuration).

> Loaders use `override=True`, so `src/.env` beats any stale shell variables.

## 3. Index the corpus (first run only)

The candidate corpus (`src/indexing/collab/data/candidates.json`, 4,731 records) must be indexed into the Qdrant `candidates` collection before search returns anything. Indexing runs programmatically via `IndexingPipeline.run(candidates)` (requires the `[indexing]` extra); there is no CLI entrypoint yet.

## 4. Run the demo backend

```bash
python presentation/backend/run.py
```

- API → `http://localhost:8000`
- OpenAPI docs → `http://localhost:8000/docs`

Try a match:

```bash
curl -X POST http://localhost:8000/api/match \
  -H "Content-Type: application/json" \
  -d '{"offer": "Senior Backend Developer with Python and distributed systems", "candidate_ids": null}'
```

`candidate_ids: null` uses the full default pool (4,001 candidates). The response contains the ranked `candidates`, the generated `queries` (`precise` / `semantic` / `bonus`) and totals.

## 5. Open the frontend

```bash
python -m http.server 8931 --directory presentation/frontend
```

Then open `http://localhost:8931`. The frontend calls the backend on `:8000` directly from the browser, so keep the backend running.

## Or: everything via Docker

```bash
docker compose up --build
```

`frontend` → `:8080`, `backend` → `:8000`, `agent` (ADK Web) → `:8001`. `src/.env` is bind‑mounted read‑only, so you can rotate keys without rebuilding.

## Next steps

- [architecture.md](architecture.md) — how the pipeline works.
- [evaluation.md](evaluation.md) — measure quality.
