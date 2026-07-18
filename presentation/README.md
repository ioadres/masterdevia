# TalentScout AI — Presentation

Interactive Master's thesis presentation for the **MultiQuery Hybrid RAG matching system**. A FastAPI backend runs the real pipeline in‑process; the frontend is a single self‑contained HTML file.

## Requirements

- Python 3.11+ with the project installed (see [root Quickstart](../docs/quickstart.md))
- `src/.env` with valid keys — required: `OPENAI_API_KEY`, `COHERE_API_KEY`; plus `QDRANT_URL` / `QDRANT_API_KEY` for your Qdrant instance
- A reachable Qdrant with the `candidates` collection indexed

## Run

### 1. Start the backend

```bash
python presentation/backend/run.py
```

Runs `uvicorn main:app --reload --port 8000` (works from any directory — it fixes up `PYTHONPATH` itself).

- Backend → `http://localhost:8000`
- API docs → `http://localhost:8000/docs`

### 2. Open the frontend

```bash
python -m http.server 8931 --directory presentation/frontend
```

Then open `http://localhost:8931`. No build step — it's a single self‑contained `index.html`. It calls the backend on `:8000` directly from the browser, so keep the backend running.

> You can also open `index.html` directly in a normal browser, but serving it over `http.server` avoids `file://` restrictions in some tools.

## Navigation

- **→ / ←** keyboard arrows
- Click the **phase chips** in the bottom bar
- Click the **→ / ←** buttons in the bottom bar

## API

```
POST http://localhost:8000/api/match
Content-Type: application/json

{
  "offer": "Senior Backend Developer...",
  "candidate_ids": null   // null = full default pool of 4001 candidates
}
```

Response:

```json
{
  "candidates": [
    { "id": 42, "score": 0.9821, "skills": ["..."], "location": "Madrid", "cv_excerpt": "..." }
  ],
  "total": 10,
  "offer": "...",
  "queries": { "precise": "...", "semantic": "...", "bonus": "..." }
}
```

## Docker

The full stack (frontend `:8080`, backend `:8000`, agent `:8001`) comes up with `docker compose up --build` from the repo root.
