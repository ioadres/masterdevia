# Architecture

TalentScout ranks candidate CVs against a job offer. The only LLM surface is a small **query‑expansion** step; everything after it is **deterministic and auditable**.

## Pipeline overview

The pipeline is a **Google ADK `Workflow`** named `match_candidate_offer_pipeline` (`src/agents/match_candidate_offer_pipeline/root_agent.py`). Its shape:

```
START
  │
  ▼
save_request                 offer + candidate_ids → workflow state
  │
  ├──────────────┬──────────────┐        fan-out (parallel LLM calls)
  ▼              ▼              ▼
precise_agent  semantic_agent  bonus_agent
  │              │              │
  └──────────────┴──────────────┘
  ▼
join_queries                 fan-in: JoinNode waits for all three
  │
  ▼
assemble_queries_node        deterministic merge → SearchQueries
  │
  ▼
search_parallel_node         hybrid dense + sparse over Qdrant → RRF (k=60)
  │
  ▼
rerank_node                  Cohere cross-encoder → top 10
  │
  ▼
bonus_adjust_node            bounded tie-break within ε=0.02
```

## Stage 1 — Query expansion (the only LLM step)

Three ADK `Agent`s (`src/agents/match_candidate_offer_pipeline/create_queries_agent/agent.py`) rewrite the raw offer into three complementary queries, all using `CREATE_QUERIES_MODEL` = `openai/gpt-5-nano` via LiteLLM (`reasoning_effort="minimal"`, `src/agents/settings.py`):

- **`precise`** — exact keywords, tuned for the BM25 sparse branch.
- **`semantic`** — a **HyDE** (Hypothetical Document Embeddings) query: instead of rephrasing the offer, it writes a hypothetical *ideal‑candidate CV*, which is embedded as a document and matched CV‑against‑CV on the dense branch.
- **`bonus`** — extracts "nice‑to‑have" / desirable signals from the offer, used only as a post‑rerank tie‑break.

### Why the three run in parallel

`bonus_agent` runs **inside** the parallel fan‑out rather than after `precise`/`semantic`. This collapses two sequential LLM stages into one — roughly **40% faster**.

**Tradeoff (documented in `root_agent.py`):** because `bonus` no longer reads `precise`/`semantic` from state, it cannot de‑duplicate against them; its instruction falls back to `(none)` and it generates purely from the offer. That's acceptable because the bonus query only feeds a *bounded* tie‑break after reranking — it never drives primary retrieval.

A `JoinNode` (`join_queries`) is the fan‑in gate: it waits for all three agents before the deterministic stages begin.

## Stage 2 — Assemble (deterministic)

`assemble_queries_node` merges the three agent outputs into a single `SearchQueries` contract (Pydantic v2). No model call.

## Stage 3 — Hybrid retrieval + RRF (deterministic)

`search_parallel_node` runs the retrieval layer (`src/retrieval/`) against the Qdrant `candidates` collection:

- **Dense branch** — Cohere `embed-multilingual-v3.0` (1024‑d, DOT distance). Query `input_type="search_query"`.
- **Sparse branch** — FastEmbed `Qdrant/bm25` (IDF modifier).
- **Fusion** — Reciprocal Rank Fusion with **`k=60`** (`src/retrieval/fusion.py`, and Qdrant‑native `RrfQuery(rrf=Rrf(k=60))` in `src/retrieval/hybrid.py`). Prefetch limits default to 50 per branch.

## Stage 4 — Rerank (deterministic)

`rerank_node` calls the Cohere cross‑encoder **`rerank-multilingual-v3.0`** (`src/retrieval/reranker.py`), returning the top **10**.

## Stage 5 — Bonus tie‑break (deterministic)

`bonus_adjust_node` applies the `bonus` signal only within a small score band: the **tie‑zone** with **`ε=0.02`** (`src/retrieval/tie_zone.py`). Candidates whose rerank scores fall within ε of each other form a zone; the bonus can reorder *within* a zone but cannot jump a candidate across a real score gap. Scores themselves are left intact.

## Data contracts

All request/response shapes are Pydantic v2 models in `src/agents/match_candidate_offer_pipeline/schemas.py` (e.g. `MatchCandidateOfferRequest` with `offer` + `candidate_ids`). Indexed candidate records follow the `Candidate` dataclass in `src/indexing/candidate.py` (core fields include `id`, names, `short_description`, `location`, `experiences`, `studies`, `skills`, `extras`).

## Corpus & pool

- **Indexed corpus:** `src/indexing/collab/data/candidates.json` — **4,731** records, indexed into the Qdrant `candidates` collection (1024‑d dense + `Qdrant/bm25` sparse, IDF modifier — `src/indexing/vector_store.py`).
- **Demo / eval default pool:** **4,001** candidates (the effective set the demo backend and evaluation run against by default).

## Runtime surfaces

- **Demo backend** — FastAPI (`presentation/backend/main.py`), runs the pipeline in‑process, exposes `POST /api/match`.
- **Agent playground** — ADK Web over `src/agents/playground_wrapper`, which wraps the pipeline as a callable tool. (ADK is pointed at the wrapper, not the raw workflow: the workflow is a `BaseNode`, not a `BaseAgent`, and would break ADK's loader.)

## Design invariants

- Only the three query agents call the model. **Never** add model calls to retrieval, fusion, rerank or tie‑break — the post‑`assemble` pipeline must stay deterministic.
- Retrieval constants (`RRF k=60`, `ε=0.02`, dense dim `1024`) are load‑bearing. Changing one means updating the README, this doc, and any report/presentation copy in the same change.
