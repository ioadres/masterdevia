# ── 1. PATH + ENV BOOTSTRAP (module level, before any other imports) ──────────
import sys
from pathlib import Path
from dotenv import load_dotenv

_SRC_DIR    = Path(__file__).resolve().parents[2] / "src"
_AGENTS_DIR = _SRC_DIR / "agents"
_ENV_PATH   = _SRC_DIR / ".env"

for _p in (str(_SRC_DIR), str(_AGENTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

load_dotenv(_ENV_PATH, override=True)

# ── 2. FRAMEWORK IMPORTS (after bootstrap) ───────────────────────────────────
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ── 3. APP + CORS ─────────────────────────────────────────────────────────────
app = FastAPI(title="TalentScout AI — Presentation API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
async def _warmup() -> None:
    """Preload the local BM25 (fastembed) model so the FIRST live search isn't
    ~2x slower than the rest. Best-effort: never block or crash startup."""
    import asyncio

    def _load() -> None:
        try:
            from retrieval.pipeline import RetrievalPipeline

            RetrievalPipeline()  # instantiates + loads the sparse embedding model
        except Exception:  # noqa: BLE001 — warmup is optional
            pass

    asyncio.get_running_loop().run_in_executor(None, _load)

# ── 4. MODELS ─────────────────────────────────────────────────────────────────
DEFAULT_CANDIDATE_IDS = list(range(1, 4001)) + [4728]

class MatchRequest(BaseModel):
    offer: str
    candidate_ids: list[int] | None = None

class CandidateOut(BaseModel):
    id: int
    score: float
    skills: list[str]
    location: str
    cv_excerpt: str

class MatchResponse(BaseModel):
    candidates: list[CandidateOut]
    total: int
    offer: str
    queries: dict | None = None  # precise, semantic, bonus if available in state
    bonus_audit: list[dict] | None = None  # per-candidate tie-zone audit entries

# ── 5. ENDPOINT ───────────────────────────────────────────────────────────────
@app.post("/api/match", response_model=MatchResponse)
async def match(req: MatchRequest):
    # ALL ADK imports are lazy (inside function) — same pattern as system_under_test.py
    from match_candidate_offer_pipeline.root_agent import root_agent
    from match_candidate_offer_pipeline.schemas import MatchCandidateOfferRequest
    from google.adk import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    ids = req.candidate_ids if req.candidate_ids is not None else DEFAULT_CANDIDATE_IDS
    request = MatchCandidateOfferRequest(offer=req.offer, candidate_ids=ids)

    session_service = InMemorySessionService()
    runner = Runner(
        app_name="match_candidate_offer_pipeline",
        node=root_agent,
        session_service=session_service,
    )
    session = await session_service.create_session(
        app_name="match_candidate_offer_pipeline",
        user_id="presentation",
    )
    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=request.model_dump_json())],
    )

    try:
        async for _event in runner.run_async(
            user_id="presentation",
            session_id=session.id,
            new_message=content,
        ):
            pass
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "error": f"{type(exc).__name__}: {exc}",
                "candidates": [],
                "total": 0,
                "offer": req.offer,
                "queries": None,
            },
        )

    updated = await session_service.get_session(
        app_name="match_candidate_offer_pipeline",
        user_id="presentation",
        session_id=session.id,
    )
    state = updated.state if updated else {}

    raw_candidates: list[dict] = state.get("best_candidates", [])
    candidates_out = [
        CandidateOut(
            id=c["id"],
            score=c["score"],
            skills=c.get("skills", []),
            location=c.get("location", ""),
            cv_excerpt=(c.get("cv", "")[:300] + "...") if len(c.get("cv", "")) > 300 else c.get("cv", ""),
        )
        for c in raw_candidates
    ]

    queries = None
    if state.get("precise_query"):
        queries = {
            "precise": state.get("precise_query", ""),
            "semantic": state.get("semantic_query", ""),
            "bonus": state.get("bonus_query", ""),
        }

    bonus_audit = state.get("bonus_audit", {}).get("entries")

    return MatchResponse(
        candidates=candidates_out,
        total=len(candidates_out),
        offer=req.offer,
        queries=queries,
        bonus_audit=bonus_audit,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
